"""Verification script for Exercise 05.5.1 (Pinhole Projection + 2D Gaussian Splatting)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ex_01_gaussian_splat_2d import GaussianSplat2D, project_world_to_pixel


def run_tests() -> None:
    # 1. Pinhole projection test (verifies T_c2w inversion)
    K = torch.tensor([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    T_c2w = torch.eye(4)
    T_c2w[:3, 3] = torch.tensor([0.0, 0.0, -5.0])

    pts = torch.tensor([[1.0, -0.5, 0.0], [0.0, 0.0, -10.0]])  # 2nd point is behind camera
    pixels, valid = project_world_to_pixel(pts, K, T_c2w)
    assert pixels.shape == (2, 2)
    assert valid.tolist() == [True, False], f"Expected [True, False], got {valid.tolist()}"
    assert torch.allclose(pixels[0], torch.tensor([420.0, 190.0]), atol=1e-4), (
        f"Expected [420.0, 190.0], got {pixels[0]}"
    )

    # 2. Differentiable 2D Gaussian Splatting fit test
    torch.manual_seed(7)
    h, w = 24, 24
    ys = torch.linspace(-1.0, 1.0, h)
    xs = torch.linspace(-1.0, 1.0, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid_xy = torch.stack([xx, yy], dim=-1)

    target = torch.zeros(h, w, 3)
    mask = (xx ** 2 + yy ** 2) < 0.35
    target[mask] = torch.tensor([0.85, 0.25, 0.45])

    model = GaussianSplat2D(num_gaussians=16)
    opt = torch.optim.Adam(model.parameters(), lr=0.06)
    for _ in range(120):
        opt.zero_grad()
        pred = model(grid_xy)
        loss = F.mse_loss(pred, target)
        loss.backward()
        opt.step()

    final_mse = loss.item()
    assert final_mse < 0.02, f"2D Gaussian Splatting did not converge: MSE={final_mse:.4f}"
    print(f"ALL TESTS PASSED for Ex 05.5.1! (Final 2DGS MSE={final_mse:.5f})")


if __name__ == "__main__":
    run_tests()
