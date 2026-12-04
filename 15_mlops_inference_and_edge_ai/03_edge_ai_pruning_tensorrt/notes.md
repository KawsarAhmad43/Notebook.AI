# 15.03 — Edge AI: Pruning, QAT, ONNX Fusion, TensorRT & On-Device Serving

## 1. What You Will Learn & Real ML Problem

Your computer vision team trained a ResNet-50 / ViT detector in FP32 on cloud GPUs. Now product wants it running at **30 FPS (<33 ms/frame)** on an embedded Jetson Orin Nano, an iPhone Neural Engine, or a drone SoC.

When you deploy the raw PyTorch FP32 model on-device:
- Latency is **140 ms** (7 FPS—unusable).
- You try 80% unstructured magnitude pruning to speed it up, and latency stays **140 ms** (zero speedup!).
- You try naive Post-Training Quantization (PTQ) to INT8, and mAP drops by 6% because outlier activations clip.

In this lesson, you will learn how real edge deployments hit 30-120 FPS without losing accuracy:
- **2:4 Structured Sparsity & Channel Pruning** (hardware-aligned compression).
- **Quantization-Aware Training (QAT) with the Straight-Through Estimator (STE)**.
- **ONNX Graph Optimization & Conv+BatchNorm Folding** (eliminating layers before inference).
- **TensorRT INT8 Calibration & On-Device Runtimes** (CoreML, ExecuTorch, llama.cpp).

---

## 2. Watch It Break (Minimal Example)

```python
import torch
import torch.nn.utils.prune as prune

layer = torch.nn.Linear(4096, 4096)
# MISTAKE: Unstructured 80% pruning zeroes out random individual weights
prune.l1_unstructured(layer, name="weight", amount=0.80)
prune.remove(layer, "weight")

# Tensor shape is STILL (4096, 4096) stored as a dense FP32 matrix!
# Dense GEMM kernels (cuBLAS / MKL / ARM NEON) multiply all 16.7M entries,
# including the 80% zeros -> 0% speedup (or slower if sparse-indexed poorly)!
```

**Why it breaks:**
Standard matrix-multiplication hardware operates on dense tiles (e.g., 16x16 Tensor Cores or SIMD vector lanes). Zeroing out scattered weights does not shrink the tensor dimensions or skip multiply-accumulate (MAC) instructions unless the hardware has explicit sparse-kernel support for a **regular pattern**.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Unstructured vs 2:4 Structured Sparsity vs Channel Pruning

1. **Unstructured Pruning:** Zeroes out any weight below a threshold. High compression in `.zip` files, **0x speedup** on standard GPUs/NPUs.
2. **2:4 Structured Sparsity (NVIDIA Ampere/Hopper/Orin):**
   In every contiguous block of **4 weights**, at least **2 must be zero**:
   ```text
   Dense 4-element block : [ 0.82, -0.04,  0.11, -0.95 ]
   2:4 Pruned block      : [ 0.82,  0.00,  0.00, -0.95 ]  (keep top-2 magnitudes)
   Compressed storage    : values=[0.82, -0.95] + 2-bit index mask
   ```
   - Cuts weight storage by ~50%.
   - NVIDIA Sparse Tensor Cores skip the 2 zeros in hardware, delivering **2x theoretical MAC throughput**.
3. **Channel / Filter Pruning:** Removes entire output channels (rows of `W`). Actually shrinks `Linear(4096, 4096)` to `Linear(4096, 2048)` -> **universal speedup** on every CPU, GPU, and NPU.

---

### B. Quantization-Aware Training (QAT) & Straight-Through Estimator (STE)

When Post-Training Quantization (PTQ) hurts accuracy (common in MobileNets, depthwise convolutions, or outlier-heavy ViTs), we use **QAT**: simulate INT8 rounding *during training* so weights adapt to quantization noise.

**The gradient problem:**
The quantize-dequantize ("fake quant") operation uses `round(x / scale)`:
```text
Forward:  q = clip(round(x / s), q_min, q_max)
          x_hat = q * s
```
The derivative of `round()` is **0 almost everywhere** and undefined at half-integers—so standard backprop kills all gradients!

**The fix — Straight-Through Estimator (STE):**
During the backward pass, pretend `round()` is the identity function (`dy/dx = 1`) inside the clipping range `[q_min * s, q_max * s]`, and `0` outside:
```text
Backward (STE):  dL / dx = (dL / dx_hat) * 1   if (q_min * s <= x <= q_max * s)
                           0                   otherwise
```
This lets SGD/Adam update the underlying FP32 weights smoothly while the forward pass sees exact INT8-quantized behavior.

---

### C. ONNX Graph Optimization & Conv + BatchNorm Folding

Before compiling a model for TensorRT, CoreML, or ONNX Runtime, the compiler runs **graph optimization**:

1. **Constant Folding:** Pre-computes static subgraphs (e.g., shape calculations, positional encoding tables) at compile time.
2. **Operator Fusion (Conv + BatchNorm + ReLU):**
   At inference time, BatchNorm is just an affine linear transform:
   ```text
   BN(z) = gamma * (z - mean) / sqrt(var + eps) + beta
   ```
   Since `z = Conv(x) = W * x + b` is also linear, we can **fold** BatchNorm directly into `Conv`'s weights and bias **before deployment**:
   ```text
   scale_factor = gamma / sqrt(var + eps)
   W_folded = W * scale_factor        (broadcast over output channels)
   b_folded = (b - mean) * scale_factor + beta
   ```
   - The BatchNorm layer disappears completely!
   - Then `Conv + ReLU` fuses into a single CUDA/NPU kernel so intermediate activations stay in fast registers instead of being written to DRAM and read back.

---

### D. TensorRT Calibration & On-Device Runtimes

- **TensorRT (NVIDIA GPUs / Jetson):** Compiles an ONNX graph into a hardware-specific `.engine` plan, auto-tuning CUDA kernels for the exact GPU architecture. For **INT8**, TensorRT runs a **calibration** pass over ~500 representative images to pick activation `scale` factors using **Entropy (KL-divergence)** or **MinMax** calibration (avoiding outlier distortion).
- **On-Device Ecosystem:**
  - **Apple Silicon / iOS:** **CoreML** (`coremltools`) targets the Apple Neural Engine (ANE).
  - **Android / Cross-platform PyTorch:** **ExecuTorch** compiles models into a tiny C++ runtime with zero Python dependency.
  - **Local LLMs:** **llama.cpp / GGUF** uses hand-tuned ARM NEON, AVX2, and Metal kernels for 4-bit/8-bit weights.

---

## 4. Code Walkthrough

1. [`implementations/edge_compression_sim.py`](implementations/edge_compression_sim.py):
   - `prune_2_4_structured()`: Enforces exact 2:4 sparsity across contiguous 4-element blocks.
   - `fold_conv_and_batchnorm()`: Algebraically merges `Conv(W, b)` + `BatchNorm(gamma, beta, mean, var)` into `(W_folded, b_folded)` and verifies `1e-12` numerical equivalence.
   - `ste_fake_quantize()`: Implements symmetric INT8 fake quantization forward pass and STE backward gradient pass.
   - `calibrate_int8_scale()`: Compares MinMax vs Percentile (99.9%) calibration when activations contain outliers.

2. [`implementations/onnx_export_and_quant.py`](implementations/onnx_export_and_quant.py):
   - Exports a PyTorch CNN/MLP to ONNX (`torch.onnx.export` with dynamic batch axis), runs `onnxruntime.quantization.quantize_dynamic` to INT8, and benchmarks FP32 vs INT8 CPU latency and output MSE.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
- **Trap 1: Claiming unstructured 80% pruning gives 5x speedup.** Without specialized sparse kernels or structured 2:4 / channel pruning, dense hardware runs at the exact same speed (1x).
- **Trap 2: Forgetting to fold BatchNorm before INT8 quantization.** Unfolded BatchNorm introduces extra intermediate activation tensors that suffer unnecessary quantization error and memory traffic.
- **Trap 3: Using MinMax calibration on activation tensors with outliers.** A single `100.0` outlier stretches the INT8 range `[-100, 100]`, crushing 99.9% of normal values `[-1, 1]` into 2 integer buckets and destroying accuracy. Use **Percentile (99.9%)** or **KL-Entropy** calibration.

### Practice Plan
1. Run the pure-Python compression, folding, and QAT simulator:
   ```bash
   python 15_mlops_inference_and_edge_ai/03_edge_ai_pruning_tensorrt/implementations/edge_compression_sim.py
   ```
2. Complete `exercises/ex_01_pruning_qat_folding.py` and verify:
   ```bash
   python 15_mlops_inference_and_edge_ai/03_edge_ai_pruning_tensorrt/exercises/verify_ex_01.py
   ```
