# 05.05 — 3D Vision: Point Clouds, Camera Geometry, NeRF & 3D Gaussian Splatting

## 1. What You Will Learn & Real ML Problem

You are building a perception stack for an autonomous vehicle that fuses LiDAR 3D points `(X, Y, Z)` with front-camera RGB pixels `(u, v)`. You load the camera pose from your dataset (`camera_to_world` matrix), multiply the 3D LiDAR points by it, divide by `Z`, and project them onto the image—only to find all cars projected upside-down, off-screen, or with negative depth!

Meanwhile, your team wants to reconstruct photorealistic 3D driving scenes from multi-view video. NeRF renders beautiful views but crawls at `0.1 FPS` (10 seconds per frame) because it queries a neural MLP 128 times per pixel. **3D Gaussian Splatting (3DGS)** flips the script: it stores explicit 3D anisotropic Gaussians and rasterizes them in tiles at **100+ FPS**.

In this lesson, you will master:
- **Pinhole Camera Geometry:** Intrinsics `K`, extrinsics `T_w2c` vs `T_c2w`, and why matrix inversion direction matters.
- **Point Clouds (PointNet++ / Voxels):** How LiDAR/depth sensors represent 3D space without a regular 2D grid.
- **NeRF Volumetric Ray-Marching:** The alpha-compositing integral `C(r) = sum T_i (1 - exp(-sigma_i * delta_i)) c_i`.
- **3D Gaussian Splatting:** Explicit anisotropic covariance (`Sigma = R S S^T R^T`), differentiable splatting, and why it renders 1000x faster than NeRF.

---

## 2. Watch It Break (Minimal Example)

Watch what happens when you pass a `camera_to_world` (`T_c2w`) pose directly into 3D-to-2D projection without inverting it to `world_to_camera` (`T_w2c`):

```python
import torch

# Camera is located at world position (0, 0, -5), looking along +Z
T_c2w = torch.eye(4)
T_c2w[:3, 3] = torch.tensor([0.0, 0.0, -5.0])  # Camera center in world coords

# A 3D point sitting at the world origin (0, 0, 0) — 5 meters IN FRONT of the camera!
P_world = torch.tensor([0.0, 0.0, 0.0, 1.0])

# BUG: Multiplying by T_c2w instead of T_w2c = inv(T_c2w)
P_cam_wrong = T_c2w @ P_world
print("Wrong Z_cam:", P_cam_wrong[2].item())  # -5.0 (looks like it's BEHIND the camera!)

# FIX: Invert T_c2w -> T_w2c
T_w2c = torch.linalg.inv(T_c2w)
P_cam_right = T_w2c @ P_world
print("Right Z_cam:", P_cam_right[2].item())  # +5.0 (5 meters in front of camera)
```

**Why it broke:**
`T_c2w` maps a point *from* camera coordinates *to* world coordinates. To project a world point onto the camera's image sensor, you need the inverse transform `T_w2c = T_c2w^{-1}`! Notice that for a rigid `[R | t]` matrix, `T_w2c = [R^T | -R^T t]`, which is faster and more numerically stable than a generic `4x4` inverse.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Pinhole Camera Projection (`3D -> 2D`)

```
World Point P_w (X_w, Y_w, Z_w, 1)
   |
   |  Extrinsics T_w2c = [R | t]   (3x4)
   v
Camera Point P_c (X_c, Y_c, Z_c)
   |
   |  Intrinsics K = [[fx,  0, cx],
   |                  [ 0, fy, cy],
   |                  [ 0,  0,  1]]
   v
Homogeneous Pixel:  [u', v', w']^T = K @ P_c
   |
   |  Perspective Divide (divide by Z_c = w')
   v
Pixel Coordinates:  u = fx * (X_c / Z_c) + cx
                    v = fy * (Y_c / Z_c) + cy
```

**Concrete example:**
Suppose `fx = fy = 500`, `cx = 320`, `cy = 240` (a `640x480` camera), and `P_c = (1.0, -0.5, 5.0)`.
- `u = 500 * (1.0 / 5.0) + 320 = 100 + 320 = 420`
- `v = 500 * (-0.5 / 5.0) + 240 = -50 + 240 = 190`

---

### B. Point Clouds: PointNet++ & Voxel Grids

LiDAR returns an unordered set of `N` points `(N, 3)` (or `(N, 4)` with intensity).
- **PointNet / PointNet++:** Since point order must not matter (permutation invariance), PointNet applies a shared MLP to every point independently, then aggregates with **max-pooling** across points. PointNet++ adds hierarchical Farthest Point Sampling (FPS) + local ball-query neighborhoods.
- **Voxel Grids (Sparse 3D Convs):** Discretize 3D space into `(X, Y, Z)` voxels (e.g., `0.1m` cubes) and run **sparse 3D convolutions** only on occupied voxels (avoiding 95% empty-air compute).

---

### C. NeRF vs. 3D Gaussian Splatting (3DGS)

**1. NeRF (Implicit Neural Volume):**
For every pixel, cast a ray `r(t) = o + t * d`, sample `M=64..128` 3D points along the ray, and query an MLP `(x, y, z, dir) -> (RGB c_i, density sigma_i)`.
Then composite colors front-to-back:
```
alpha_i = 1 - exp(-sigma_i * delta_i)        (opacity of step i)
T_i     = prod_{j < i} (1 - alpha_j)         (transmittance: light surviving to step i)
C(r)    = sum_i T_i * alpha_i * c_i
```
*Bottleneck:* Rendering a `1080p` frame (`2M` pixels x `128` samples = `256M` MLP forward passes) takes seconds.

**2. 3D Gaussian Splatting (Explicit Primitives):**
Instead of an MLP, represent the scene as a cloud of `N` explicit 3D ellipsoids (Gaussians), each storing:
- Position `mu` `(3,)`
- Anisotropic Covariance `Sigma = R S S^T R^T` (quaternion `q` + 3D scale `s`)
- Opacity `alpha` + View-dependent color (Spherical Harmonics)

During rendering, project all 3D Gaussians onto the 2D screen, sort by depth per `16x16` screen tile, and alpha-blend in CUDA—achieving **100+ FPS** with full differentiability!

In 2D (for learning the exact math), an anisotropic Gaussian with center `mu = (mx, my)`, scales `(sx, sy)`, and rotation `theta` has covariance:
```
R = [[cos(theta), -sin(theta)],
     [sin(theta),  cos(theta)]]
S = diag(sx, sy)
Sigma = R @ S @ S^T @ R^T

G(p) = exp(-0.5 * (p - mu)^T @ Sigma^{-1} @ (p - mu))
```

---

## 4. Code Walkthrough

1. [`implementations/pinhole_and_volume_rendering.py`](implementations/pinhole_and_volume_rendering.py):
   - `invert_se3(T)`: Clean rigid `[R^T | -R^T t]` inverse without `torch.linalg.inv`.
   - `project_world_to_pixel(points_w, K, T_w2c)`: Projects `(N, 3)` world points to `(N, 2)` pixels + valid-depth mask `(Z_cam > 0)`.
   - `volume_render_rays(rgb, sigma, deltas)`: Implements NeRF's `T_i * alpha_i * c_i` compositing using `torch.cumprod`.

2. [`implementations/gaussian_splat_2d_fitter.py`](implementations/gaussian_splat_2d_fitter.py):
   - `GaussianSplat2D`: Parameterizes `K` 2D Gaussians (`mu`, `log_scale`, `theta`, `color`, `logit_alpha`).
   - `forward(grid_xy)`: Builds `2x2` covariance matrices `Sigma = R S^2 R^T`, evaluates Mahalanobis distance across all pixels `(H, W)`, and alpha-composites Gaussians onto the canvas.
   - `fit_target_image()`: Optimizes the Gaussians with Adam to reconstruct a synthetic target pattern.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Interview Traps
1. **Trap: "Confusing `T_c2w` and `T_w2c` (or OpenCV vs OpenGL camera axes)."**
   - *Reality:* Always check two things: (a) does the dataset store `camera_to_world` (NeRF/Blender) or `world_to_camera` (COLMAP/OpenCV)? And (b) is `+Z` forward (OpenCV) or `-Z` forward (OpenGL/Blender)?
2. **Trap: "Why does 3DGS use `R S S^T R^T` instead of learning the 6 entries of `Sigma` directly?"**
   - *Reality:* A covariance matrix must be **symmetric positive semi-definite (PSD)**. Gradient descent on raw matrix entries easily breaks PSD-ness (producing negative variances and NaNs). Factorizing `Sigma = R S S^T R^T` with `S = diag(exp(log_s))` guarantees PSD for *any* gradient step!

### Practice Plan
1. Run both implementation scripts:
   ```bash
   python 05_computer_vision_and_transfer_learning/05_3d_vision_nerf_gaussian_splatting/implementations/pinhole_and_volume_rendering.py
   python 05_computer_vision_and_transfer_learning/05_3d_vision_nerf_gaussian_splatting/implementations/gaussian_splat_2d_fitter.py
   ```
2. Complete `exercises/ex_01_gaussian_splat_2d.py` and verify with:
   ```bash
   python 05_computer_vision_and_transfer_learning/05_3d_vision_nerf_gaussian_splatting/exercises/verify_ex_01.py
   ```
