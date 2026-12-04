# 05.01 — Conv2d via im2col, Receptive Fields & Depthwise Convs

## 1. What You Will Learn & Real ML Problem

Imagine you are deploying a real-time defect detector on a factory camera streaming `1080x1920` RGB frames at 60 FPS. Your first prototype uses a naive nested-loop 2D convolution in C or Python, and it runs at 2 frames per second. Why? Because sliding a tiny `3x3` window across millions of pixels with nested loops wastes 95% of your GPU's compute units—modern GPUs are built to multiply giant dense matrices (GEMM), not chase scattered `3x3` memory patches.

To hit 60 FPS, deep learning frameworks (cuDNN, PyTorch, TensorRT) do two things:
1. **Lower the convolution into a single matrix multiplication** using `im2col` (Image-to-Column), turning sliding windows into a contiguous GEMM call.
2. **Factorize heavy `3x3` convolutions into Depthwise Separable Convolutions** (like MobileNet), cutting FLOPs by ~8–9x with minimal accuracy loss.

In this lesson, you will master:
- Exact output shape math with padding, stride, and dilation (and why off-by-one errors break skip connections).
- Effective Receptive Field (ERF) vs theoretical receptive field.
- How `im2col` + GEMM actually executes `Conv2d` in memory.
- Why `1x1` convolutions and Depthwise Separable Convolutions dominate edge vision and modern backbones.

---

## 2. Watch It Break (Minimal Example)

What happens when you stack convolutions with stride or dilation without checking output dimensions, or confuse parameter count with compute (FLOPs)?

```python
import torch
import torch.nn as nn

# Input feature map: (Batch=2, Channels=64, Height=32, Width=32)
x = torch.randn(2, 64, 32, 32)

# Residual branch: 3x3 conv with dilation=2, padding=1, stride=1
conv = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=2)
out = conv(x)

# Attempt residual addition: x + out
# RuntimeError: The size of tensor a (32) must match the size of tensor b (30) at non-singleton dimension 3
residual = x + out
```

**Why it broke:**
When `dilation=2`, a `3x3` kernel has an *effective* kernel size of `D * (K - 1) + 1 = 2 * (3 - 1) + 1 = 5`.
With `padding=1`, the output height is:
`H_out = floor((32 + 2*1 - 2*(3-1) - 1) / 1) + 1 = floor((32 + 2 - 4 - 1) / 1) + 1 = 30`.
You needed `padding=2` (equal to `dilation` when `K=3, S=1`) to preserve the `32x32` spatial resolution!

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Output Shape Formula & Receptive Fields

For an input tensor `(N, C_in, H, W)` and a kernel of size `K`, padding `P`, stride `S`, and dilation `D`:

```
Effective kernel span:  K_eff = D * (K - 1) + 1
Output height:          H_out = floor((H + 2*P - K_eff) / S) + 1
                              = floor((H + 2*P - D*(K - 1) - 1) / S) + 1
Output width:           W_out = floor((W + 2*P - D*(K - 1) - 1) / S) + 1
```

**Concrete example:**
Suppose `H = 8, K = 3, P = 1, S = 2, D = 1`:
`H_out = floor((8 + 2 - 1*(2) - 1) / 2) + 1 = floor(7 / 2) + 1 = 3 + 1 = 4`.

**Theoretical vs. Effective Receptive Field (ERF):**
- Two stacked `3x3` convolutions (stride 1) have the same theoretical receptive field (`5x5`) as one `5x5` convolution, because each pixel in layer 2 sees a `3x3` patch of layer 1, and each border pixel of that patch sees 1 pixel further out (`3 + 2 = 5`).
- Cost comparison for `C` channels:
  - One `5x5`: `25 * C^2` parameters.
  - Two `3x3`: `2 * 9 * C^2 = 18 * C^2` parameters (28% cheaper + extra ReLU non-linearity!).
- **Effective Receptive Field:** Not all pixels in a `5x5` receptive field contribute equally. Because central paths have many more routes through the grid than corner paths, the gradient/activation sensitivity follows a **Gaussian** concentrated at the center. That is why modern architectures (ConvNeXt, dilated convs, ViTs) explicitly widen receptive fields.

---

### B. How `im2col` + GEMM Works

A `Conv2d` weight tensor has shape `(C_out, C_in, K_h, K_w)`.
Instead of sliding this 4D filter across `(N, C_in, H, W)` in 6 nested loops, `im2col` extracts every `C_in x K_h x K_w` patch that the kernel will touch and flattens each patch into a **column** (or row) of a 2D matrix:

```
Input Image: (N, C_in, H, W)
   |
   |  im2col (extract & flatten all H_out * W_out patches)
   v
Col Matrix X_col: (N * H_out * W_out,  C_in * K_h * K_w)
                                              x
Weight Matrix W_col: (C_in * K_h * K_w,  C_out)
   |
   |  Single BLAS GEMM:  Y_col = X_col @ W_col + bias
   v
Output Matrix Y_col: (N * H_out * W_out,  C_out)
   |
   |  Reshape & Transpose
   v
Output Tensor: (N, C_out, H_out, W_out)
```

**Concrete numbers:**
Let `N = 2`, `C_in = 3`, `H = 4`, `W = 4`, `K = 3`, `P = 0`, `S = 1`, `C_out = 16`.
- `H_out = (4 - 3)/1 + 1 = 2`, `W_out = 2`. Total spatial positions per image = `2 * 2 = 4`.
- Each patch has `3 * 3 * 3 = 27` numbers.
- `X_col` has shape `(2 * 4, 27) = (8, 27)`.
- `W_col` has shape `(27, 16)`.
- `X_col @ W_col` produces `(8, 16)`, which reshapes to `(2, 2, 2, 16)` and transposes to `(2, 16, 2, 2)`.

**Memory trade-off:** `im2col` duplicates overlapping pixels in memory by up to `K_h * K_w` times (e.g., `9x` for a `3x3` conv). That is why production libraries tile `im2col` in SRAM/shared memory (implicit GEMM) rather than materializing the entire `X_col` matrix in global VRAM at once.

---

### C. `1x1` Convolutions & Depthwise Separable Convolutions

A standard `3x3` convolution mixes **spatial neighbors** and **channels** simultaneously in one big step:
```
Standard Conv FLOPs (per output pixel) = C_in * C_out * K * K
```
For `C_in = 256, C_out = 256, K = 3`, that is `256 * 256 * 9 = 589,824` multiply-adds per pixel.

**Depthwise Separable Convolution** (MobileNet / Xception) splits this into two cheap steps:
1. **Depthwise Conv (`groups = C_in`):** Apply one separate `3x3` filter *per input channel* (no cross-channel mixing).
   - FLOPs per pixel: `C_in * K * K`
2. **Pointwise Conv (`1x1` conv):** Mix the channels at each pixel using a `1x1` convolution.
   - FLOPs per pixel: `C_in * C_out`

```
Total Separable FLOPs = C_in * K * K + C_in * C_out

Speedup ratio = (C_in * C_out * K^2) / (C_in * K^2 + C_in * C_out)
              = 1 / (1/C_out + 1/K^2)
```
When `C_out = 256` and `K = 3`, `1/256 + 1/9 ≈ 1/8.6` — nearly **9x fewer FLOPs and parameters**!

---

## 4. Code Walkthrough

Check the two files inside `implementations/`:

1. [`implementations/conv2d_im2col_numpy.py`](implementations/conv2d_im2col_numpy.py):
   - `compute_output_dims(h, w, k_h, k_w, stride, padding, dilation)`: Implements the exact floor formula.
   - `im2col_2d(x, k_h, k_w, stride, padding, dilation)`: Pads `x` with `np.pad`, then uses vectorized index broadcasting (`i0 + i1`, `j0 + j1`) to extract all patches in one NumPy indexing operation—no slow Python loops over pixels.
   - `conv2d_im2col(x, weight, bias, ...)`: Reshapes `weight` to `(C_in * K_h * K_w, C_out)`, multiplies `cols @ w_col`, adds bias, and reshapes back to `(N, C_out, H_out, W_out)`.
   - `verify_against_pytorch()`: Runs random tensors through both our NumPy `conv2d_im2col` and `torch.nn.Conv2d` and asserts `np.allclose(..., atol=1e-5)`.

2. [`implementations/pytorch_conv_patterns.py`](implementations/pytorch_conv_patterns.py):
   - `DepthwiseSeparableConv`: Clean PyTorch `nn.Module` combining `groups=in_channels` spatial conv + `1x1` pointwise conv + BatchNorm + ReLU6.
   - `count_params_and_flops(...)`: Profiles a 4-stage CNN to demonstrate how **early layers** (`224x224`) have tiny parameter counts but **huge FLOPs**, while **late layers** (`7x7`) have **huge parameter counts** but tiny FLOPs.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Interview Traps
1. **Trap: "1x1 convs are always cheap."**
   - *Reality:* A `1x1` conv has `C_in * C_out` parameters, which looks small. But if you place it at high spatial resolution (`H=224, W=224`), its FLOPs are `224 * 224 * C_in * C_out`, which can dominate inference latency. Always separate **parameter count** (memory for weights) from **MACs/FLOPs** (compute & activation memory).
2. **Trap: "Depthwise convs are always 9x faster on GPU."**
   - *Reality:* Depthwise `3x3` convs have very low **arithmetic intensity** (few FLOPs per byte loaded from VRAM), making them **memory-bandwidth bound** on GPUs. On mobile CPUs/NPUs they are much faster; on datacenter GPUs (A100/H100), standard `3x3` or fused ConvNeXt blocks often utilize Tensor Cores better.
3. **Trap: "Why does `im2col` waste memory?"**
   - *Reality:* Materializing `X_col` expands memory by `K_h * K_w` (9x for `3x3`). Production cuDNN kernels use **implicit GEMM** (computing `im2col` addresses on the fly in registers/shared memory) or **Winograd** (`F(2x2, 3x3)` reduces multiplications by 2.25x for `3x3` stride-1 convs).

### Practice Plan
1. Run the implementation scripts:
   ```bash
   python 05_computer_vision_and_transfer_learning/01_convolutions_im2col/implementations/conv2d_im2col_numpy.py
   python 05_computer_vision_and_transfer_learning/01_convolutions_im2col/implementations/pytorch_conv_patterns.py
   ```
2. Complete `exercises/ex_01_im2col_conv2d.py` (fill in the `TODO` blocks using the hints).
3. Run the automated verifier:
   ```bash
   python 05_computer_vision_and_transfer_learning/01_convolutions_im2col/exercises/verify_ex_01.py
   ```
