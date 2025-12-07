import torch
from golu import GoLU  # assumes your GoLU nn.Module is importable


DEVICES = []  # exposed global (you can also alias as `devices` if you like)

def discover_devices():
    """
    Populate the global DEVICES list with available backends.
    """
    global DEVICES
    devs = ["cpu"]

    # CUDA (NVIDIA)
    if torch.cuda.is_available():
        devs.append("cuda")

    # XPU (Intel opneAPI)
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            devs.append("xpu")
    except Exception:
        pass

    # MPS (Apple Metal)
    try:
        if torch.backends.mps.is_built() and torch.backends.mps.is_available():
            devs.append("mps")
    except Exception:
        pass

    DEVICES[:] = devs


def run_golu_on_devices(
    shape=(5, 5),
    alpha=1.0,
    beta=1.0,
    gamma=1.0,
    seed=42,
):
    """
    Create identical inputs per device, run GoLU forward/backward, and print results.
    Returns a dict of tensors per device.
    """
    if not DEVICES:
        discover_devices()

    print(f"Discovered devices: {DEVICES}")

    # Seed once for reproducibility, create canonical CPU tensor
    torch.manual_seed(seed)
    x_cpu_master = torch.randn(*shape, requires_grad=True)
    print(f"\nGoLU Input (cpu, master copy) - \n{x_cpu_master}")

    for device in DEVICES:
        # clone the same values to each device
        x = x_cpu_master.detach().clone().to(device).requires_grad_(True)
        act = GoLU(alpha=alpha, beta=beta, gamma=gamma).to(device)

        print(f"\n=== Device: {device} ===")
        print(f"GoLU Input ({device}) - \n{x}")

        y = act(x)
        print(f"GoLU Output ({device}) - \n{y}")

        loss = y.sum()
        loss.backward()
        print(f"GoLU Grad ({device}) - \n{x.grad}")


if __name__ == "__main__":
    discover_devices()
    run_golu_on_devices()
