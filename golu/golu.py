"""
The following file contains the functional and API interface of Gompertz Linear Units.

References - 
    - I. Das, M. Safari, S. Adriaensen, F. Hutter, “Gompertz Linear Units: Leveraging Asymmetry for Enhanced Learning
      Dynamics”. Accepted for presentation at the 39th Annual Conference on Neural Information Processing Systems, 2025. 
    - Paper - https://arxiv.org/pdf/2502.03654
"""
import torch
from torch import Tensor, nn
from torch.autograd import Function

from typing import Tuple

from .backends.loader import _compile_and_load_backend


# =============================================================================
# Device-aware Autograd Function
# =============================================================================
class GoLUFunction(Function):
    """
    Autograd function for the GoLU activation. At runtime, this dispatches to a device-specific extension.

    Each backend module must export:
        - golu_forward(x, alpha, beta, gamma) -> Tensor
        - golu_backward(grad_output, x, alpha, beta, gamma) -> Tensor

    Implementation details:
        - We enforce contiguity for kernel-friendly memory access.
        - We ensure forward/backward use the same device, with clear errors otherwise.
        - Backends are compiled and loaded lazily upon first use for that device.
    """

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        alpha: float,
        beta: float,
        gamma: float
    ) -> Tensor:
        ctx.save_for_backward(x)
        ctx.alpha, ctx.beta, ctx.gamma = float(alpha), float(beta), float(gamma)
        impl = _compile_and_load_backend(x.device.type)
        return impl.golu_forward(x, ctx.alpha, ctx.beta, ctx.gamma)

    @staticmethod
    def backward(
        ctx,
        grad_output: Tensor
    ) -> Tuple[Tensor, None, None, None]:
        (x,) = ctx.saved_tensors
        alpha, beta, gamma = ctx.alpha, ctx.beta, ctx.gamma
        impl = _compile_and_load_backend(x.device.type)
        return torch.nan_to_num(impl.golu_backward(grad_output, x, alpha, beta, gamma), nan=0.0), None, None, None


# =============================================================================
# Public API: functional + module
# =============================================================================
def golu(
    x: Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0
) -> Tensor:
    """
    Functional Gompertz Linear Unit (GoLU) Activation Function.

    GoLU is a novel self-gated activation function that leverages the asymmetry of the Gompertz function to
    improve the learning dynamics of neural networks. The Gompertz function is a classical S-shaped function which
    acts as the CDF of the Standard Gumbel Distribution.
    
    **Definition**
        GoLU(x) = x * Gompertz(x), where Gompertz(x) = alpha * exp(-beta * exp(-gamma * x))
    
    **Why GoLU?**
        - The gate's right-skewed asymmetry suppresses inputs more strongly than symmetric self-gated activations
          (e.g., GELU, Swish), thereby reducing output variance in the latent space.
        - A lower slope around the origin (GoLU'(0) = Gompertz(0) < 0.5) implies reduced sensitivity to small
          perturbations in inputs, contributing to smoother training and improved generalisation.
        - GoLU induces a more “spread” weight distribution compared to symmetric activations, which helps networks
          learn more diverse features.
        - The empirical results across a wide range of tasks (classification, segmentation, language modelling, and
          diffusion) show GoLU out-performing or matching state-of-the-art activations, particularly when using
          appropriate learning rates and optimisation regimes.
    
    **Parameter Restrictions**
        - The module currently treats alpha, beta, gamma as fixed constants (not learnable).  
          Negative values are disallowed since they break the classical S-shape of the Gompertz gate.
    
    **Device-aware Execution**
        - Ths module **does not** implicitly move inputs across devices; it expects `x` to already reside on
          the correct device. Execution is dispatched to the backend associated with `x.device.type`. If no
          backend is available for that device, a clear error is raised.
    
    **Example Usage**
        >>> import torch
        >>> from golu import golu
        >>> x = torch.randn(3, 3, device='cuda')
        >>> y = golu(x)
    
    Args:
        alpha (float, optional): Controls the upper asymptote or scale of the gate. Defaults to 1.0.
        beta (float, optional): Controls the gate displacement along input-axis. Defaults to 1.0.
        gamma (float, optional): Controls the growth rate of the gate. Defaults to 1.0.
    """
    return GoLUFunction.apply(x, float(alpha), float(beta), float(gamma))


class GoLU(nn.Module):
    
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0
    ) -> None:
        """
        Gompertz Linear Unit (GoLU) Activation Function.

        GoLU is a novel self-gated activation function that leverages the asymmetry of the Gompertz function to
        improve the learning dynamics of neural networks. The Gompertz function is a classical S-shaped function which
        acts as the CDF of the Standard Gumbel Distribution.
        
        **Definition**
            - GoLU(x) = x * Gompertz(x), where Gompertz(x) = alpha * exp(-beta * exp(-gamma * x))
        
        **Why GoLU?**
            - The gate's right-skewed asymmetry suppresses inputs more strongly than symmetric self-gated activations
              (e.g., GELU, Swish), thereby reducing output variance in the latent space.
            - A lower slope around the origin (GoLU'(0) = Gompertz(0) < 0.5) implies reduced sensitivity to small
              perturbations in inputs, contributing to smoother training and improved generalisation.
            - GoLU induces a more “spread” weight distribution compared to symmetric activations, which helps networks
              learn more diverse features.
            - The empirical results across a wide range of tasks (classification, segmentation, language modelling, and
              diffusion) show GoLU out-performing or matching state-of-the-art activations, particularly when using
              appropriate learning rates and optimisation regimes.
        
        **Parameter Restrictions**
            - The module currently treats alpha, beta, gamma as fixed constants (not learnable).  
              Negative values are disallowed since they break the classical S-shape of the Gompertz gate.
        
        **Device-aware Execution**
            - This module **does not** implicitly move inputs across devices; it expects `x` to already reside on
              the correct device. Execution is dispatched to the backend associated with `x.device.type`. If no
              backend is available for that device, a clear error is raised.
        
        **Example Usage**
            >>> import torch
            >>> from golu import GoLU
            >>> activation = GoLU()
            >>> x = torch.randn(3, 3, device='cuda')
            >>> y = activation(x)
        
        Args:
            alpha (float, optional): Controls the upper asymptote or scale of the gate. Defaults to 1.0.
            beta (float, optional): Controls the gate displacement along input-axis. Defaults to 1.0.
            gamma (float, optional): Controls the growth rate of the gate. Defaults to 1.0.
        """
        super().__init__()
        self._validate_params(alpha, beta, gamma)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)

    def _validate_params(
        self,
        alpha: float,
        beta: float,
        gamma: float
    ) -> None:
        """
        Ensure parameters are finite and non-negative (to preserve classical S-shape).
        """
        for name, v in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
            if not torch.isfinite(torch.tensor(v)):
                raise ValueError(
                    f"Parameter '{name}' must be a finite float, got {v}."
                )
            if v <= 0.0:
                raise ValueError(
                    f"Parameter '{name}' must be non-negative to preserve the Gompertz gate S-shape (got {v})."
                )

    def forward(
        self,
        x: Tensor
    ) -> Tensor:
        """
        Apply the GoLU activation using the device-aware backend.
        """
        return GoLUFunction.apply(x, float(self.alpha), float(self.beta), float(self.gamma))
