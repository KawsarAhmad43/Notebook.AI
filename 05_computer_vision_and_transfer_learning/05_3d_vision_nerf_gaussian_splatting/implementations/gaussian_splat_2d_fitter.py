"""Differentiable 2D Anisotropic Gaussian Splatting Fitter in PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianSplat2D(nn.Module):
    """
    Represents an image as K explicit 2D anisotropic Gaussians with
    Sigma_k = R(theta_k) S(s_k) S(s_k)^T R(theta_k)^T.
    """

    def __init__(self, num_gaussians: int = 32) -> None:
        super().__init__()
        self.mu = nn.Parameter(torch.rand(num_gaussians, 2) * 2.0 - 1.0)  # [-1, 1]
        self.log_scale = nn.Parameter(torch.full((num_gaussians, 2), -2.2))
        self.theta = nn.Parameter(torch.zeros(num_gaussians))
        self.color = nn.Parameter(torch.rand(num_gaussians, 3))
        self.logit_alpha = nn.Parameter(torch.zeros(num_gaussians))

    def forward(self, grid_xy: torch.Tensor) -> torch.Tensor:
        """
        Render Gaussians onto a (H, W, 2) coordinate grid in [-1, 1]^2.
        Returns: (H, W, 3) RGB image in [0, 1].
        """
        h, w, _ = grid_xy.shape
        k = self.mu.shape[0]

        scales = torch.exp(self.log_scale).clamp(min=1e-3, max=1.0)  # (K, 2)
        cos_t = torch.cos(self.theta)
        sin_t = torch.sin(self.theta)

        # Build 2x2 rotation matrices R: (K, 2, 2)
        R = torch.stack(
            [
                torch.stack([cos_t, -sin_t], dim=-1),
                torch.stack([sin_t, cos_t], dim=-1),
            ],
            dim=-2,
        )
        # Sigma = R @ diag(s^2) @ R^T  ->  inv(Sigma) = R @ diag(1 / s^2) @ R^T
        inv_var = 1.0 / (scales ** 2 + 1e-6)  # (K, 2)
        inv_sigma = R @ (inv_var.unsqueeze(-1) * R.transpose(-1, -2))  # (K, 2, 2)

        # Difference (H, W, K, 2)
        diff = grid_xy.unsqueeze(2) - self.mu.view(1, 1, k, 2)
        # Mahalanobis distance: d^T inv_sigma d
        mahal = torch.einsum("hwki,kij,hwkj->hwk", diff, inv_sigma, diff)
        gauss = torch.exp(-0.5 * mahal)  # (H, W, K)

        alpha = torch.sigmoid(self.logit_alpha).view(1, 1, k) * gauss  # (H, W, K)
        rgb = torch.sigmoid(self.color).view(1, 1, k, 3)

        # Soft additive/alpha-normalized splatting for clean 2D fitting
        weights = alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-5)
        canvas = (weights.unsqueeze(-1) * rgb).sum(dim=2)
        return canvas.clamp(0.0, 1.0)


def fit_target_image() -> None:
    torch.manual_seed(42)
    h, w = 32, 32
    ys = torch.linspace(-1.0, 1.0, h)
    xs = torch.linspace(-1.0, 1.0, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid_xy = torch.stack([xx, yy], dim=-1)  # (H, W, 2)

    # Synthetic target: colorful diagonal circle + square
    target = torch.zeros(h, w, 3)
    dist = torch.sqrt((xx + 0.3) ** 2 + (yy + 0.2) ** 2)
    target[dist < 0.45] = torch.tensor([0.9, 0.2, 0.3])
    box = (xx > 0.1) & (xx < 0.7) & (yy > 0.0) & (yy < 0.6)
    target[box] = torch.tensor([0.2, 0.7, 0.9])

    model = GaussianSplat2D(num_gaussians=24)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)

    for step in range(150):
        opt.zero_grad()
        pred = model(grid_xy)
        loss = F.mse_loss(pred, target)
        loss.backward()
        opt.step()
        if step in (0, 75, 149):
            print(f"Step {step:3d} | MSE={loss.item():.5f}")


if __name__ == "__main__":
    fit_target_image()
