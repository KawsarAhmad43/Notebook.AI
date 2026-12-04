"""Pinhole 3D-to-2D Camera Projection and NeRF Volumetric Ray-Marching."""

from __future__ import annotations

import torch


def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Exact rigid-body inverse of a (4, 4) SE(3) matrix: [R^T | -R^T t]."""
    R = T[:3, :3]
    t = T[:3, 3:4]
    T_inv = torch.eye(4, dtype=T.dtype, device=T.device)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3:4] = -R.T @ t
    return T_inv


def project_world_to_pixel(
    points_w: torch.Tensor, K: torch.Tensor, T_w2c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Project (N, 3) world points onto pixel coordinates using intrinsics K (3, 3)
    and world-to-camera extrinsics T_w2c (4, 4).
    Returns:
        pixels: (N, 2) (u, v)
        valid_mask: (N,) boolean mask where Z_cam > 1e-4
    """
    n = points_w.shape[0]
    ones = torch.ones((n, 1), dtype=points_w.dtype, device=points_w.device)
    pts_hom = torch.cat([points_w, ones], dim=-1)  # (N, 4)

    pts_cam = (T_w2c @ pts_hom.T).T[:, :3]  # (N, 3)
    z = pts_cam[:, 2:3]
    valid_mask = (z[:, 0] > 1e-4)

    uv_hom = (K @ pts_cam.T).T  # (N, 3)
    pixels = uv_hom[:, :2] / z.clamp(min=1e-4)
    return pixels, valid_mask


def volume_render_rays(
    rgb: torch.Tensor, sigma: torch.Tensor, deltas: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    NeRF volumetric ray-marching compositing:
      C(r) = sum_i T_i * (1 - exp(-sigma_i * delta_i)) * c_i
    Args:
        rgb: (R, M, 3) predicted colors along R rays with M samples each
        sigma: (R, M) predicted volume densities (>= 0)
        deltas: (R, M) step distances between adjacent samples
    Returns:
        comp_rgb: (R, 3) rendered pixel colors
        weights: (R, M) compositing weights T_i * alpha_i
    """
    alpha = 1.0 - torch.exp(-sigma * deltas)  # (R, M)
    # Transmittance T_i = prod_{j < i} (1 - alpha_j), starting with T_0 = 1
    ones = torch.ones((alpha.shape[0], 1), dtype=alpha.dtype, device=alpha.device)
    transmittance = torch.cumprod(torch.cat([ones, 1.0 - alpha + 1e-10], dim=-1), dim=-1)[:, :-1]
    weights = transmittance * alpha  # (R, M)
    comp_rgb = torch.sum(weights.unsqueeze(-1) * rgb, dim=1)  # (R, 3)
    return comp_rgb, weights


if __name__ == "__main__":
    K = torch.tensor([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    T_c2w = torch.eye(4)
    T_c2w[:3, 3] = torch.tensor([0.0, 0.0, -5.0])
    T_w2c = invert_se3(T_c2w)

    pts = torch.tensor([[0.0, 0.0, 0.0], [1.0, -0.5, 0.0]])
    px, valid = project_world_to_pixel(pts, K, T_w2c)
    print("Projected pixels:", px, "Valid:", valid)

    rgb = torch.rand(4, 64, 3)
    sigma = torch.rand(4, 64) * 2.0
    deltas = torch.full((4, 64), 0.05)
    rendered, _ = volume_render_rays(rgb, sigma, deltas)
    print("NeRF rendered ray colors shape:", rendered.shape)
