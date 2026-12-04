# 04.05 — FP16 vs BF16, AMP, Gradient Checkpointing & torch.compile

## 1. What You Will Learn & Real ML Problem

You scale your Transformer from 12 layers to 48 layers in FP32. Suddenly you hit `CUDA out of memory` before batch size 4 even finishes one forward pass, and Tensor Cores sit idle because they only run at peak speed on 16-bit inputs.

You switch naively to FP16 (`model.half()`). Now VRAM drops in half — **and your loss turns into `NaN` on step 3**. Why? Because FP16 can only represent numbers up to `65,504` and small gradients below `6e-5` underflow to `0.0`!

Modern training stacks solve both problems together:
1. **BF16 Automatic Mixed Precision (AMP):** Keeps FP32's massive dynamic range while halving activation VRAM and unlocking 2x–4x Tensor Core throughput — without needing `GradScaler`.
2. **Activation (Gradient) Checkpointing:** Drops activation memory from $O(L)$ layers to $O(\sqrt{L})$ by trading ~33% extra forward compute during backward.
3. **`torch.compile`:** Captures the PyTorch graph and fuses elementwise chains (like LayerNorm, GELU, residual adds) into single Triton GPU kernels, eliminating memory-bandwidth round-trips.

---

## 2. Watch It Break (Minimal Example)

Here is why FP16 overflows/underflows while BF16 survives the exact same numbers:

```python
import struct

def fp16_max_and_min():
    # FP16: 1 sign, 5 exponent (bias 15), 10 mantissa
    # Max exponent = 30 -> 2^(30-15) * (1 + 1023/1024) = 65504.0
    # Min normal   = 2^(1-15) = 2^-14 ~= 6.10e-5
    return 65504.0, 2.0 ** -14

def bf16_max_and_min():
    # BF16: 1 sign, 8 exponent (bias 127), 7 mantissa (same range as FP32!)
    # Max normal ~= 3.39e38, Min normal = 2^-126 ~= 1.18e-38
    return 3.38953139e38, 2.0 ** -126

fp16_max, fp16_min = fp16_max_and_min()
grad = 1e-6  # Typical small gradient in deep layers
print("FP16 underflow:", 0.0 if grad < fp16_min else grad)  # -> 0.0 (gradient vanishes!)
print("FP16 overflow :", float("inf") if 70000.0 > fp16_max else 70000.0)  # -> inf -> NaN!
print("BF16 survives :", grad, "and", 70000.0)  # Both represented cleanly!
```

**Why it broke:** FP16 only allocates **5 bits** to the exponent (`max = 65,504`, `min normal = 6.1e-5`). When you compute `exp(12)` inside a Softmax or sum a large dot product, it overflows to `inf`, and `inf / inf = NaN`. When a small gradient (`1e-6`) is stored in FP16, it flushes to `0.0`, stalling learning.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### IEEE-754 Bit Layouts: FP32 vs FP16 vs BF16
```text
FP32 (32 bits): [S | EEEEEEEE (8) | MMMMMMMMMMMMMMMMMMMMMMM (23)]  Range: ~1e-38 to 3.4e38
FP16 (16 bits): [S | EEEEE (5)    | MMMMMMMMMM (10)]              Range: ~6e-5  to 65,504
BF16 (16 bits): [S | EEEEEEEE (8) | MMMMMMM (7)]                  Range: ~1e-38 to 3.4e38
```

- **BF16 ("Brain Float 16")** is literally FP32 with the bottom 16 mantissa bits chopped off!
- **Trade-off:** BF16 has slightly coarser precision (7 mantissa bits $\approx 3$ decimal digits vs FP16's 10 bits $\approx 3.3$ digits), but neural network training cares far more about **dynamic range** than 4th-decimal precision.

### Automatic Mixed Precision (AMP) & `GradScaler`
AMP does **not** cast everything blindly to 16-bit. It maintains an **allowlist/denylist** per operator:
- **16-bit (BF16/FP16) on Tensor Cores:** `Linear`, `MatMul`, `Conv2d`, `bmm` (compute-bound ops).
- **FP32 (full precision) for stability:** `Softmax`, `CrossEntropyLoss`, `LayerNorm` / `RMSNorm` reductions, `exp`, `log`, and **master weights + optimizer states** (`m`, `v`).

Why does **FP16** need `GradScaler` while **BF16** does not?
- In FP16, gradients $< 6 \times 10^{-5}$ underflow to `0.0`. `GradScaler` multiplies the loss by a large factor (e.g. $2^{16} = 65,536$) before `.backward()` so gradients shift into FP16's representable range, then unscales them back in FP32 before `optimizer.step()` (skipping the step if any `inf`/`NaN` occurred).
- In **BF16**, the exponent is 8 bits (identical to FP32), so gradients never underflow above $10^{-38}$ — **`GradScaler` is completely unnecessary**.

### Activation (Gradient) Checkpointing: $O(L) \to O(\sqrt{L})$ VRAM
During normal backprop through $L$ layers, you must cache every layer's activations in VRAM: memory = $O(L)$.
With **Activation Checkpointing** (splitting $L$ layers into $\sqrt{L}$ segments):
1. During forward, save activations **only at the $\sqrt{L}$ segment boundaries**; discard intermediate activations inside each segment.
2. During backward, when a segment is reached, re-run its forward pass on the fly to regenerate its intermediate activations, then immediately run its backward pass and free them.

```text
Normal Backprop (L=16):
  Save: [A1, A2, A3, ..., A16]  -> 16 activations in VRAM -> O(L)

Checkpointed (sqrt(L)=4 segments of 4):
  Forward saves only boundaries: [A1, A5, A9, A13] (4 activations)
  Backward on Seg 4: recompute [A14, A15, A16], backprop, free!
  Peak VRAM = 4 boundaries + 4 in-flight = O(sqrt(L)), Compute = +1 extra forward (~33% overhead)
```

### `torch.compile`: Graph Capture & Operator Fusion
Standard PyTorch ("eager mode") launches one CUDA kernel per operation (`x * 2`, `+ b`, `relu`). Each tiny kernel reads from slow GPU HBM (global memory) and writes back to HBM.
`torch.compile(model)` uses:
1. **TorchDynamo:** Captures Python bytecode into an FX graph.
2. **AOTAutograd:** Traces both forward and backward graphs ahead of time.
3. **TorchInductor:** Generates fused **Triton** kernels that load `x` into fast GPU SRAM once, run `mul -> add -> relu` in registers, and write the result to HBM once — often giving 1.3x–2.0x speedups on memory-bound layers.

---

## 4. Code Walkthrough

Inside `implementations/`, you have two files:

1. **`implementations/precision_and_checkpointing_sim.py`** (pure Python, zero external dependencies):
   - Simulates BF16 truncation (`float32 -> bf16` by masking the lower 16 bits of IEEE-754 binary32), compares FP16 vs BF16 underflow/overflow on real gradient & softmax values, and models peak VRAM + FLOPs for Standard vs $O(\sqrt{L})$ Activation Checkpointing.

2. **`implementations/amp_compile_trainer.py`** (production PyTorch Trainer):
   - Modular training loop supporting `torch.amp.autocast(device_type, dtype=torch.bfloat16)`, `GradScaler` (automatically enabled only for `float16`), gradient accumulation, `torch.utils.checkpoint.checkpoint`, `torch.compile`, and VRAM / tokens-per-second benchmarking.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Casting Softmax / Cross-Entropy reductions directly to FP16:** `exp(x)` overflows `65,504` at $x > 11.09$, producing `NaN`. Always keep reductions and loss computation in FP32 (which `torch.amp.autocast` handles automatically).
2. **Using `GradScaler` with BF16:** Unnecessary overhead; `GradScaler` is strictly for FP16's 5-bit exponent.
3. **Expecting `torch.compile` to be faster on step 1:** Step 1 incurs compilation overhead (graph capture + Triton autotuning). Always benchmark after warmup steps, and avoid data-dependent Python `if` branches inside `forward` that cause graph breaks.

### Practice Plan
```bash
python 04_deep_learning_and_model_making/05_mixed_precision_and_compile/implementations/precision_and_checkpointing_sim.py
python 04_deep_learning_and_model_making/05_mixed_precision_and_compile/exercises/verify_ex_01.py
```
In `exercises/ex_01_amp_and_checkpointing.py`, you will implement `float_to_bf16_round_trunc`, compute activation checkpointing memory/compute trade-offs, and run the FP32 vs BF16 AMP vs Checkpointing benchmark (both analytical simulator and live PyTorch benchmark if PyTorch is available).
