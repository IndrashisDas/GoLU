"""
Unit tests for the GoLU activation and its kernels.
"""

import unittest
import torch
from golu import GoLU

torch.manual_seed(42)

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")

DTYPES_BY_DEVICE = {
    "cpu":  {torch.float32, torch.bfloat16},
    "cuda": {torch.float32, torch.float16, torch.bfloat16},
}

# Drop unsupported CUDA bf16 dynamically
if "cuda" in DEVICES and not torch.cuda.is_bf16_supported():
    DTYPES_BY_DEVICE["cuda"].discard(torch.bfloat16)


class TestGoLU(unittest.TestCase):

    def test_backend_presence(self):
        for device in DEVICES:
            with self.subTest(device=device):
                x = torch.randn(10, device=device, dtype=torch.float32, requires_grad=True)
                act = GoLU().to(device=device)
                y = act(x)
                self.assertEqual(y.device.type, device)
                y.sum().backward()
                self.assertIsNotNone(x.grad)
    
    def test_golu_forward(self):
        alpha_values = [0.5, 1.0, 1.5]
        beta_values  = [0.5, 1.0, 1.5]
        gamma_values = [0.5, 1.0, 1.5]

        for device in DEVICES:
            for dtype in DTYPES_BY_DEVICE[device]:
                for alpha in alpha_values:
                    for beta in beta_values:
                        for gamma in gamma_values:
                            with self.subTest(device=device, dtype=dtype, alpha=alpha, beta=beta, gamma=gamma):
                                x = torch.randn(10, device=device, dtype=dtype, requires_grad=True)
                                act = GoLU(alpha=alpha, beta=beta, gamma=gamma).to(device=device, dtype=dtype)
                                y = act(x)
                                self.assertEqual(y.device.type, device)
                                self.assertFalse(torch.isnan(y).any(), f"NaNs in forward")

    def test_golu_backward(self):
        alpha_values = [0.5, 1.0, 1.5]
        beta_values  = [0.5, 1.0, 1.5]
        gamma_values = [0.5, 1.0, 1.5]

        for device in DEVICES:
            for dtype in DTYPES_BY_DEVICE[device]:
                for alpha in alpha_values:
                    for beta in beta_values:
                        for gamma in gamma_values:
                            with self.subTest(device=device, dtype=dtype, alpha=alpha, beta=beta, gamma=gamma):
                                x = torch.randn(10, device=device, dtype=dtype, requires_grad=True)
                                act = GoLU(alpha=alpha, beta=beta, gamma=gamma).to(device=device, dtype=dtype)
                                y = act(x)
                                y.sum().backward()
                                self.assertIsNotNone(x.grad)
                                self.assertFalse(torch.isnan(x.grad).any(), f"NaNs in backward")
                                x.grad = None

    def test_edge_cases(self):
        for device in DEVICES:
            for dtype in DTYPES_BY_DEVICE[device]:
                with self.subTest(device=device, dtype=dtype):
                    act = GoLU().to(device=device, dtype=dtype)

                    # Zero input
                    x = torch.zeros(10, device=device, dtype=dtype, requires_grad=True)
                    y = act(x)
                    self.assertFalse(torch.isnan(y).any())
                    y.sum().backward()
                    self.assertIsNotNone(x.grad)
                    self.assertFalse(torch.isnan(x.grad).any())
                    x.grad = None

                    # Large magnitude
                    if dtype == torch.float16:
                        large, small = 60000.0, -60000.0
                    else:
                        large, small = 1e6, -1e6

                    for val in (large, small):
                        x = torch.full((10,), val, device=device, dtype=dtype, requires_grad=True)
                        y = act(x)
                        self.assertFalse(torch.isnan(y).any())
                        y.sum().backward()
                        self.assertIsNotNone(x.grad)
                        self.assertFalse(torch.isnan(x.grad).any())
                        x.grad = None
    
    def test_cpu_cuda_match(self):
        if "cuda" not in DEVICES:
            self.skipTest("CUDA not available")

        alpha_values = [0.5, 1.0, 1.5]
        beta_values  = [0.5, 1.0, 1.5]
        gamma_values = [0.5, 1.0, 1.5]

        for dtype in DTYPES_BY_DEVICE["cuda"]:
            # fp16 tolerances need to be looser
            atol = 1e-2 if dtype == torch.float16 else 1e-4
            rtol = 1e-2 if dtype == torch.float16 else 1e-4

            for alpha in alpha_values:
                for beta in beta_values:
                    for gamma in gamma_values:
                        with self.subTest(dtype=dtype, alpha=alpha, beta=beta, gamma=gamma):
                            x_cpu = torch.randn(50, dtype=dtype, requires_grad=True, device="cpu")
                            x_cuda = x_cpu.detach().clone().to("cuda").requires_grad_(True)

                            act_cpu  = GoLU(alpha=alpha, beta=beta, gamma=gamma).to("cpu", dtype=dtype)
                            act_cuda = GoLU(alpha=alpha, beta=beta, gamma=gamma).to("cuda", dtype=dtype)

                            # Forward
                            y_cpu  = act_cpu(x_cpu)
                            y_cuda = act_cuda(x_cuda)

                            # Compare forward
                            self.assertTrue(
                                torch.allclose(y_cpu, y_cuda.cpu(), atol=atol, rtol=rtol),
                                f"Forward mismatch for dtype={dtype}, alpha={alpha}, beta={beta}, gamma={gamma}"
                            )

                            # Backward
                            y_cpu.sum().backward()
                            y_cuda.sum().backward()
                            
                            self.assertTrue(
                                torch.allclose(x_cpu.grad, x_cuda.grad.cpu(), atol=atol, rtol=rtol),
                                f"Backward mismatch for dtype={dtype}, alpha={alpha}, beta={beta}, gamma={gamma}"
                            )


if __name__ == "__main__":
    unittest.main()
