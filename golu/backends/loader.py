"""
Minimal backend loader for different devices. Given a device type, compile + load the matching extension once and cache
it for subsequent calls.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple, Any

from torch.utils.cpp_extension import load as _torch_load


# =============================================================================
# Backend registry
# =============================================================================
@dataclass(frozen=True)
class BackendSpec:
    """
    Specification for a device backend extension.
    """
    name: str
    sources: Tuple[str, ...]
    extra_cflags: Tuple[str, ...] = ("-O3",)
    extra_cuda_cflags: Tuple[str, ...] = ("--use_fast_math", "--extended-lambda")


# Map torch device types -> build/load specification
_BACKEND_REGISTRY: Dict[str, BackendSpec] = {
    # CPU
    "cpu": BackendSpec(
        name="golu_cpu_extension",
        sources=("./golu/backends/cpu/golu_cpu.cpp", "./golu/backends/cpu/golu_cpu_kernel.cpp"),
    ),
    # CUDA (NVIDIA)
    "cuda": BackendSpec(
        name="golu_cuda_extension",
        sources=("./golu/backends/cuda/golu_cuda.cpp", "./golu/backends/cuda/golu_cuda_kernel.cu"),
    ),
    # AMD ROCm
    # AMD GPUs directly consume CUDA kernels by HIP-ifying them internally.
    # So we consume the existing CUDA kernel for GoLU
    "hip": BackendSpec(
        name="golu_hip_extension",
        sources=("./golu/backends/cuda/golu_cuda.cpp", "./golu/backends/cuda/golu_cuda_kernel.cu"),
    ),
    # TODO: Habana Gaudi HPU (Intel AI accelerators)
    "hpu": BackendSpec(
        name="golu_hpu_extension",
        sources=("./golu/backends/hpu/golu_hpu.cpp", "./golu/backends/hpu/golu_hpu_kernel.cu"),
    ),
    # TODO: Graphcore IPU
    "ipu": BackendSpec(
        name="golu_ipu_extension",
        sources=("./golu/backends/ipu/golu_ipu.cpp", "./golu/backends/ipu/golu_ipu_kernel.cu"),
    ),
    # Apple Metal
    "mps": BackendSpec(
        name="golu_mps_extension",
        sources=("./golu/backends/mps/golu_mps.cpp", "./golu/backends/mps/golu_mps_kernel.cu"),
    ),
    # TODO: AWS Inferentia / Trainium Neuron SDK
    "neuron": BackendSpec(
        name="golu_neuron_extension",
        sources=("./golu/backends/neuron/golu_neuron.cpp", "./golu/backends/neuron/golu_neuron_kernel.cu"),
    ),
    # TODO: AWS NeuronX (Trainium 2)
    "neuronx": BackendSpec(
        name="golu_neuronx_extension",
        sources=("./golu/backends/neuronx/golu_neuronx.cpp", "./golu/backends/neuronx/golu_neuronx_kernel.cu"),
    ),
    # TODO: ONNX Runtime backend
    "ort": BackendSpec(
        name="golu_ort_extension",
        sources=("./golu/backends/ort/golu_ort.cpp", "./golu/backends/ort/golu_ort_kernel.cu"),
    ),
    # TODO: Experimental backends (fill in real sources if applicable)
    "vulkan": BackendSpec(
        name="golu_vulkan_extension",
        sources=("./golu/backends/vulkan/golu_vulkan.cpp", "./golu/backends/vulkan/golu_vulkan_kernel.cu"),
    ),
    # TODO: Google XLA (Accelerated Linear Algebra, used in JAX / TensorFlow)
    "xla": BackendSpec(
        name="golu_xla_extension",
        sources=("./golu/backends/xla/golu_xla.cpp", "./golu/backends/xla/golu_xla_kernel.cu"),
    ),
    # Intel oneAPI
    "xpu": BackendSpec(
        name="golu_xpu_extension",
        sources=("./golu/backends/xpu/golu_xpu.cpp", "./golu/backends/xpu/golu_xpu_kernel.cpp"),
    ),
}


# =============================================================================
# Cached backend loader
# =============================================================================
# lru_cache is a function decorator in the Python standard library (functools) that automatically caches the results
# of a function so it doesn’t need to recompute them the next time it’s called with the same arguments.
@lru_cache(maxsize=None)
def _compile_and_load_backend(
    device_type: str
) -> Any:
    """
    Load and cache the extension for specific devices.

    Args:
        device_type (str): Torch device type. Supported devices include cpu, cuda, mps, hip, xpu, vulkan, xla, \
            hpu, ipu, neuron, neuronx, ort

    Returns:
        Any: Loaded extension module exposing `golu_forward` and `golu_backward`.
    """
    device = device_type.lower()

    # Non-executable placeholders used by PyTorch for shape-only or deferred exec
    # meta device: 
    #     Allows to instantiate models and tensors without allocating memory on CPU or GPU.
    #     Useful when you want to inspect shapes and build networks without committing to real memory usage.
    # lazy device: 
    #     Used by LazyTensor and lazy backends that defer actual computation until the full graph is known.
    #     Part of the LazyTensor / XLA infrastructure for certain accelerators
    # Needs to be only called in forward pass as backward pass can only be run if the forward pass is run.
    if device in {"meta", "lazy"}:
        raise RuntimeError(
            f"Cannot execute GoLU on '{device}'. Move the tensor to a real device."
        )

    spec = _BACKEND_REGISTRY.get(device, None)
    if spec is None:
        raise ValueError(
            f"Unknown/unsupported device type '{device}'"
        )

    try:
        mod = _torch_load(
            name=spec.name,
            sources=list(spec.sources),
            extra_cflags=list(spec.extra_cflags),
            extra_cuda_cflags=list(spec.extra_cuda_cflags),
        )
        # Ensure the extension provides the required entry points
        if not hasattr(mod, "golu_forward") or not hasattr(mod, "golu_backward"):
            raise RuntimeError(
                f"Extension '{spec.name}' for '{device}' is missing required symbols (golu_forward, golu_backward)"
            )
        return mod
    except Exception as e:
        # Normalize any toolchain/compilation/linking error into a RuntimeError
        raise RuntimeError(
            f"Failed to compile and load GoLU backend for '{device}': {e}"
        ) from e
