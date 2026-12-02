# 05.05 — 3D Vision: Point Clouds, Camera Geometry, NeRF & 3D Gaussian Splatting

## First-Principles Intuition
2D pixels lose depth and occlusion; robotics, AR/VR, and autonomous vehicles reason in 3D coordinates and radiance fields.

## Core Internals
- Pinhole camera intrinsics/extrinsics, epipolar geometry, depth/stereo projection.
- PointNet++ / Voxel grids for LiDAR & point clouds.
- NeRF (MLP volumetric ray-marching) vs 3D Gaussian Splatting (explicit anisotropic Gaussians + tile rasterization at 100+ FPS).

## Key Equations & Mental Checks
- `C(r) = sum T_i (1 - exp(-sigma_i delta_i)) c_i`

## Industry Context
Used at Tesla, Waymo, Apple Vision, Meta Reality Labs, and 3D world generation startups.

## Common Interview Traps
- Confusing world-to-camera extrinsic matrix inversion during 3D-to-2D projection.

## Implementation Targets
- Pinhole camera 3D-to-2D projector + differentiable 2D Gaussian splat fitter.

## Exercises
- Ex 05.5.1: Fit a set of 2D anisotropic Gaussians via differentiable splatting in PyTorch to reconstruct an image.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
