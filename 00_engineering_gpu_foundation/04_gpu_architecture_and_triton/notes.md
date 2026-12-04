# 00.04 — GPU Architecture (HBM/SRAM, Roofline) & Custom Triton Kernels

## 1. What You Will Learn & Real ML Problem
Suppose you write a custom Softmax or RMSNorm in PyTorch by chaining standard ops: `max`, `sub`, `exp`, `sum`, `div`. Even though the math is tiny, your custom op runs **4x–5x slower** than FlashAttention or a Triton fused kernel.

Why? Because **GPUs are starving for memory bandwidth, not math units**. Every separate PyTorch op reads the full tensor from slow GPU High-Bandwidth Memory (**HBM**, ~3.35 TB/s on H100) and writes the result right back to HBM.

Today you will learn the GPU memory hierarchy (SMs, Warps, Tensor Cores, SRAM vs. HBM), how to use the **Roofline Model** to prove whether a kernel is memory-bound or compute-bound, why **kernel fusion** cuts HBM traffic 3x–5x, and how to write a blocked/tiled GPU kernel in **OpenAI Triton**.

---

## 2. Watch It Break (Minimal Example)
```python
import torch

def unfused_softmax(x: torch.Tensor) -> torch.Tensor:
    # Each line launches a separate CUDA kernel and round-trips `x` to HBM!
    m = x.max(dim=-1, keepdim=True).values   # HBM read (N*D) + write (N)
    z = x - m                                # HBM read (N*D + N) + write (N*D)
    e = torch.exp(z)                         # HBM read (N*D) + write (N*D)
    s = e.sum(dim=-1, keepdim=True)          # HBM read (N*D) + write (N)
    return e / s                             # HBM read (N*D + N) + write (N*D)
```

For a `(4096, 4096)` FP16 tensor (33.5 MB), this unfused function moves **~300 MB** across HBM instead of **67 MB** (1 read + 1 write). Nearly 80% of the runtime is wasted waiting on HBM!

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. GPU Hardware Hierarchy: HBM vs. Shared SRAM
An NVIDIA H100 GPU has **132 Streaming Multiprocessors (SMs)**. Inside each SM, threads execute in lockstep groups of 32 called **Warps**, and specialized **Tensor Cores** perform 4x4 / 16x16 matrix multiplies in a single cycle.

```text
┌────────────────────────────────────────────────────────────────┐
│  Off-Chip HBM3 (Global Memory): 80 GB   |  ~3.35 TB/s (SLOW)   │
└──────────────────────────▲─────────────────────────▲───────────┘
                           │ (Every unfused op       │
                           │  pays this trip!)       │
┌──────────────────────────▼─────────────────────────▼───────────┐
│  On-Chip Shared SRAM / L1 Cache: ~256 KB/SM | ~20+ TB/s (FAST) │
│  Registers:                      ~256 KB/SM | Fastest          │
│  SM Compute:  Warps (32 threads) + Tensor Cores (989 TFLOP/s)  │
└────────────────────────────────────────────────────────────────┘
```

- **HBM** is huge (80 GB) but ~6x–10x slower than on-chip **SRAM**.
- **SRAM** is tiny (~256 KB per SM) but blazingly fast (~20+ TB/s). You fit **tiles** (blocks) of a matrix or row into SRAM, do all math there, and write back to HBM once.

### B. The Roofline Model: Math vs. Memory Bandwidth
How fast *can* a kernel run on a given GPU? The **Roofline Model** answers this with two formulas:

```text
Arithmetic Intensity:   I = FLOPs / Bytes_HBM           (FLOPs per Byte moved)
Achievable Perf:        Perf = min(Peak_FLOPs, I * BW_HBM)
```

On an **H100 SXM** (`Peak_FLOPs = 989 TFLOP/s` FP16, `BW_HBM = 3.35 TB/s`):
- **Ridge Point:** `989 / 3.35 ≈ 295.2 FLOPs/Byte`.
  - If `I < 295.2`, the kernel hits the **memory-bandwidth roof** (`memory-bound`).
  - If `I >= 295.2`, the kernel hits the **compute roof** (`compute-bound`).

Compare two real kernels (`FP16`, 2 bytes/element):
1. **Large Matmul (`M = N = K = 4096`):**
   - `FLOPs = 2 * 4096^3 ≈ 137.4 GFLOPs`
   - `Bytes_HBM = (4096^2 + 4096^2 + 4096^2) * 2 ≈ 100.7 MB`
   - `I = 137.4e9 / 100.7e6 = 1365.3 FLOPs/Byte` (`>> 295.2`) -> **Compute-bound!** Achieves ~989 TFLOP/s.
2. **Elementwise ReLU (`4096 x 4096`):**
   - `FLOPs = 1 * 4096^2` (1 comparison per element)
   - `Bytes_HBM = 2 * 4096^2 * 2` (1 read + 1 write = 4 bytes/element)
   - `I = 1 / 4 = 0.25 FLOPs/Byte` (`<< 295.2`) -> **Memory-bound!** Achieves only `0.25 * 3.35 = 0.84 TFLOP/s` (<0.1% of peak!).

### C. Kernel Fusion & Online Tiled Softmax
Because elementwise ops, Softmax, and LayerNorm/RMSNorm all have low arithmetic intensity (`I ≈ 0.25–5`), **fusing** multiple ops into one kernel keeps intermediate values in SRAM/registers and cuts HBM round-trips 3x–5x.

What if a row is too long to fit in SRAM at once? **Online Softmax** processes the row in tiles of `block_size`, maintaining a running max `m` and running exp-sum `l`:
- When a new tile has a larger max `new_m = max(m, tile_m)`, rescale the old sum: `l = l * exp(m - new_m) + sum(exp(tile - new_m))`.
- This is the exact trick behind **FlashAttention**.

### D. OpenAI Triton Programming Model
Triton lets you write blocked GPU kernels in Python without manual CUDA thread indexing or shared-memory bank-conflict math:
- `tl.program_id(0)`: Which row/tile this program instance owns.
- `tl.arange(0, BLOCK_SIZE)`: Vectorized offset array (must be a power of 2).
- `tl.load(ptr + offsets, mask=mask, other=-inf)`: Coalesced HBM read into SRAM/registers.
- `tl.store(out_ptr + offsets, val, mask=mask)`: Coalesced HBM write.

---

## 4. Code Walkthrough (`implementations/`)
1. **`implementations/roofline_and_tiled_softmax.py` (From-Scratch, Zero Dependencies):**
   - `GPUSpec` defines `H100_SXM` and `A100_SXM` and computes `ridge_point`.
   - `roofline_analysis(...)` computes `I`, achievable TFLOP/s, GPU utilization %, and `"compute-bound"` vs `"memory-bound"`.
   - `tiled_online_softmax_row(row, block_size)` simulates SRAM tiling using online `(m, l)` rescaling and verifies `< 1e-12` error against naive Softmax.
2. **`implementations/fused_softmax_triton.py` (Production OpenAI Triton):**
   - `@triton.jit def _fused_softmax_kernel(...)` loads one row into SRAM/registers with `tl.load`, computes `max`, `exp`, `sum`, `/` in-register, and writes once with `tl.store`.
   - `triton_softmax(x)` launches the 1D grid `(n_rows,)` with `BLOCK_SIZE = triton.next_power_of_2(n_cols)` and verifies numerical parity with `torch.softmax`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **"Fewer FLOPs = faster kernel" (FALSE):** If an algebraic trick saves 20% FLOPs on a memory-bound kernel but adds one extra HBM read/write pass, it will run **slower**, not faster. Always optimize **HBM bytes moved** first when `I < ridge_point`.
2. **Non-power-of-2 `BLOCK_SIZE` in Triton:** Triton vector instructions require power-of-2 block sizes (`triton.next_power_of_2(n_cols)`) with a `mask = col_offsets < n_cols` guard.
3. **SRAM capacity limit:** Making `BLOCK_SIZE` huge (e.g. 65536) can exceed per-SM SRAM/register limits and hurt **occupancy** (fewer concurrent warps hiding memory latency).

### Run & Practice Commands
```powershell
# 1. Run the from-scratch Roofline analyzer & tiled online Softmax simulator
python 00_engineering_gpu_foundation/04_gpu_architecture_and_triton/implementations/roofline_and_tiled_softmax.py

# 2. Run the production Triton fused Softmax (requires Linux + CUDA GPU + triton)
python 00_engineering_gpu_foundation/04_gpu_architecture_and_triton/implementations/fused_softmax_triton.py

# 3. Complete exercises/ex_01_roofline_and_fused_softmax.py, then verify:
python 00_engineering_gpu_foundation/04_gpu_architecture_and_triton/exercises/verify_ex_01.py
```
