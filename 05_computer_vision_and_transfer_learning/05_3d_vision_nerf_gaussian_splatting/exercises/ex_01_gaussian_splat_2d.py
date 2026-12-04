"""
Exercise 05.5.1: Pinhole 3D-to-2D Projection & Differentiable 2D Gaussian Splatting.

Complete the TODOs below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import torch
import torch.nn as nn


def project_world_to_pixel(
    points_w: torch.Tensor, K: torch.Tensor, T_c2w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    TODO 1: Given (N, 3) world points, (3, 3) intrinsics K, and (4, 4) camera-to-world
    extrinsics T_c2w:
      1. Invert T_c2w to get T_w2c!
      2. Transform points_w (homogeneous) to camera coordinates (X_c, Y_c, Z_c).
      3. Project via K and divide by Z_c to get (N, 2) pixel coordinates.
      4. Return (pixels, valid_mask) where valid_mask is (Z_c > 1e-4).
    """
    raise NotImplementedError("Implement project_world_to_pixel")


class GaussianSplat2D(nn.Module):
    """
    TODO 2: Implement differentiable 2D anisotropic Gaussian splatting.
      - Store learnable parameters: mu (K, 2), log_scale (K, 2), theta (K,),
        color (K, 3), logit_alpha (K,).
      - In forward(grid_xy) where grid_xy has shape (H, W, 2):
        1. Compute scales = exp(log_scale).clamp(min=1e-3, max=1.0).
        2. Build 2x2 rotation matrix R from theta and compute
           inv_sigma = R @ diag(1 / scales^2) @ R^T.
        3. Compute Mahalanobis distance d^T inv_sigma d for every pixel & Gaussian.
        4. Evaluate gauss = exp(-0.5 * mahal), alpha = sigmoid(logit_alpha) * gauss,
           and blend sigmoid(color) across K Gaussians to return (H, W, 3) in [0, 1].
    """

    def __init__(self, num_gaussians: int = 24) -> None:
        super().__init__()
        raise NotImplementedError("Initialize GaussianSplat2D parameters")

    def forward(self, grid_xy: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement GaussianSplat2D forward")
