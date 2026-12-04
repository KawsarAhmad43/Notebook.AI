# 15.02 — LLM Inference: PagedAttention, Speculative Decoding & Quantization

## 1. What You Will Learn & Real ML Problem

Your team deploys a 70B FP16 LLM on an 80 GB H100 (or 2x 80 GB H100s) using a naive HuggingFace `model.generate()` loop. Two things go wrong immediately:
1. **VRAM Waste (70% Fragmentation):** You pre-allocate a contiguous KV cache for `max_seq_len = 4096` and `batch = 32`. Even though most user prompts + replies are only 400 tokens, the GPU reserves memory for 4,096 tokens per request. You hit **OOM at batch=8** while 70% of your allocated KV-cache sits empty.
2. **<5% GPU Compute Utilization:** Generating 1 token at `batch = 1` on a 70B FP16 model (140 GB of weights) requires streaming all 140 GB from HBM (GPU memory) to SRAM for just ~140 GFLOPs of math. On an H100 (989 TFLOPs FP16 compute, 3.35 TB/s HBM bandwidth), loading weights takes **41.8 ms**, while the math takes **0.14 ms**. Your expensive tensor cores sit idle 99% of the time!

In this lesson, you will master the four pillars of modern LLM serving:
- **Roofline Math:** Compute-bound **Prefill (TTFT)** vs Bandwidth-bound **Decode (TPOT)**.
- **PagedAttention & Continuous Batching (vLLM):** Eliminating KV-cache fragmentation.
- **Speculative Decoding:** Lossless 2x-3x decode speedup via draft-and-verify.
- **Post-Training Quantization (PTQ):** Shrinking weights/KV-cache (FP8, INT8, AWQ/GPTQ 4-bit) to cut memory bandwidth bottlenecks.

---

## 2. Watch It Break (Minimal Example)

```python
import torch

# Naive static KV-cache pre-allocation for 32 concurrent requests
# Model: Llama-3-8B (32 layers, 8 KV heads via GQA, head_dim=128, FP16=2B)
batch_size = 32
max_seq_len = 8192
kv_bytes_per_token = 2 * 32 * 8 * 128 * 2  # 131,072 bytes (~128 KB/token)

# Static pre-allocation reserves the worst-case length for ALL 32 requests:
static_kv_cache = torch.empty(
    (32, 2, batch_size, 8, max_seq_len, 128), dtype=torch.float16, device="cuda"
)
# 32 * 8192 * 128 KB = 33.55 GB reserved!
# If actual average sequence length is 512 tokens, 31.45 GB (93.7%) is wasted!
```

**Why it breaks:**
- **Internal fragmentation:** Reserving `max_seq_len` when a request only uses 512 tokens wastes 93.7% of that slot.
- **External fragmentation:** Variable-length requests leaving gaps in contiguous GPU memory cannot be reused by new requests.
- **Static batching:** If 1 request in a batch of 32 writes a 2,000-token essay while the other 31 finish at 100 tokens, those 31 slots sit idle until the longest request finishes.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Roofline Model: Prefill (TTFT) vs Decode (TPOT)

Every LLM request has two distinct phases:
1. **Prefill (Time To First Token — TTFT):** Processes all `S_in` prompt tokens **in parallel** (matrix-matrix multiply).
   - **Arithmetic Intensity** = `FLOPs / Bytes Loaded`.
   - With `S_in = 1024` tokens, we load the weights *once* and multiply against 1024 vectors -> Arithmetic Intensity is high (~1000 FLOPs/byte) -> **Compute-bound** (limited by GPU TFLOPs).
2. **Decode (Time Per Output Token — TPOT):** Generates 1 token at a time autoregressively (matrix-vector multiply).
   - At `batch = 1`, we load *all* `2 * P` bytes of FP16 weights just to perform `2 * P` FLOPs -> Arithmetic Intensity = **1 FLOP/byte** -> **Memory-bandwidth-bound**.

```text
H100 SXM Ridge Point = 989 TFLOPs / 3.35 TB/s = ~295 FLOPs/byte

  FLOPs/s ^
  989 TF  |                      /---------------------- Compute-Bound (Prefill, Large Batch)
          |                    /
          |                  /
          |                /
          |   Decode B=1 /  (1 FLOP/byte -> ~3.35 TFLOPs/s = 0.3% GPU utilization!)
          +-------------------------------------------> Arithmetic Intensity (FLOPs/Byte)
                        1       295
```

**Key insight:** You cannot speed up `batch=1` decode by buying a GPU with more TFLOPs unless it also has higher **HBM bandwidth**—OR you shrink the bytes loaded via **quantization**—OR you increase arithmetic intensity by **batching** or **speculative decoding**.

---

### B. KV-Cache Math, Continuous Batching & PagedAttention (vLLM)

During decode, we cache Key and Value tensors so we don't recompute past tokens:

```text
KV Bytes per Token = 2 (K & V) * num_layers * num_kv_heads * head_dim * bytes_per_elem
```

- **Llama-3-70B (GQA with 8 KV heads, 80 layers, head_dim=128, FP16):**
  `2 * 80 * 8 * 128 * 2 = 327,680 bytes/token` (~320 KB/token).
  (Without GQA—if it had 64 KV heads—it would be 8x larger: 2.56 MB/token!)

**Continuous Batching:** Instead of waiting for an entire batch to finish, the scheduler operates at the **iteration (token) level**. The moment Request A emits `<EOS>`, its slot is freed and Request D enters on the very next decode step.

**PagedAttention:** Inspired by OS virtual memory:
- KV cache is divided into fixed-size **blocks** (e.g., `block_size = 16` tokens).
- A **Block Table** maps each request's logical KV blocks `[0, 1, 2]` to non-contiguous physical GPU blocks `[7, 2, 19]`.
- **Zero external fragmentation** and tiny internal fragmentation (at most `block_size - 1` tokens in the last block).
- **Prefix Sharing (Copy-on-Write):** If 16 requests share the same 2,000-token system prompt, they all point to the **same physical blocks** in read-only mode, saving 16x VRAM on the prompt!

---

### C. Speculative Decoding (Lossless 2x-3x Decode Speedup)

Because `batch=1` decode is memory-bandwidth-bound, verifying **5 tokens in parallel** takes almost the exact same wall-clock time as generating **1 token** (we still load the 70B weights only once!).

How it works:
1. A tiny **Draft Model** (e.g., 1B or 7B, or a Medusa/EAGLE head) quickly generates `gamma` candidate tokens (say `gamma = 4`).
2. The **Target Model** (e.g., 70B) runs **one parallel forward pass** over all `gamma + 1` positions, producing exact target probabilities `p(x)` for all positions simultaneously.
3. **Rejection Sampling:** For each draft token `x_i` with draft probability `q(x_i)` and target probability `p(x_i)`:
   - If `u < min(1, p(x_i) / q(x_i))` (where `u ~ Uniform(0, 1)`), **accept** `x_i`.
   - On the first rejection, **resample** from the residual distribution `norm(max(0, p(x) - q(x)))` and stop.
   - If all `gamma` tokens are accepted, sample 1 bonus token from `p_{gamma+1}`, giving `gamma + 1` tokens in 1 target pass!

**Why it is 100% lossless:** The math guarantees the final sampled token sequence follows the **exact** target distribution `p(x)`.

**Speedup formula:**
```text
Speedup ~ (1 + E[accepted]) / (1 + c * gamma)
```
where `c = T_draft / T_target` (cost ratio of 1 draft step to 1 target step, typically `0.03 - 0.10`).
Example: `gamma = 5`, `c = 0.05`, `E[accepted] = 3.5` -> `(1 + 3.5) / (1 + 0.25) = 3.6x` speedup!

---

### D. Post-Training Quantization (PTQ)

To shrink weight size and HBM bandwidth usage:
- **W8A8 (INT8 / FP8):** Both weights and activations in 8-bit. Cuts weight VRAM by 2x and uses INT8/FP8 Tensor Cores (2x peak compute on H100).
- **W4A16 (AWQ / GPTQ):** Weights in 4-bit (packed 2 per byte), activations stay in FP16. Cuts weight VRAM and HBM traffic by **~3.5x-4x**! Great for bandwidth-bound decode.
  - **Group-wise affine quantization:** Instead of 1 scale per tensor, use 1 FP16 `scale` and `zero_point` per group of 128 weights (`w_fp16 = scale * (w_int4 - zero)`).
  - **AWQ** protects the ~1% salient weight channels (identified by activation magnitudes) from quantization error via per-channel scaling.
- **GGUF (llama.cpp):** CPU/Apple Silicon friendly formats (`Q4_K_M`, `Q8_0`) using block-wise super-blocks for fast CPU SIMD/Metal inference.

---

## 4. Code Walkthrough

1. [`implementations/inference_simulator.py`](implementations/inference_simulator.py):
   - `roofline_ttft_tpot()`: Computes arithmetic intensity, Prefill TTFT, and Decode TPOT for any model size, batch size, and GPU spec (e.g., H100 vs A100).
   - `PagedKVCache`: Implements a virtual-to-physical block allocator with `allocate_sequence()`, `append_token()`, `share_prefix()` (Copy-on-Write), and fragmentation accounting.
   - `simulate_speculative_decoding()`: Runs actual rejection sampling over synthetic draft/target distributions, verifies lossless target distribution match, and measures empirical speedup.
   - `benchmark_group_quantization()`: Implements affine INT8 and INT4 group-wise quantization/dequantization in pure Python and compares VRAM + MSE reconstruction error.

2. [`implementations/quant_benchmark_pytorch.py`](implementations/quant_benchmark_pytorch.py):
   - Production PyTorch benchmark comparing FP32/FP16 vs `torch.ao.quantization.quantize_dynamic` (INT8) vs simulated W4A16 group quantization on latency, memory footprint, and output MSE.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
- **Trap 1: Optimizing for `batch = 1` latency instead of `throughput / $` at `batch = 64`.** At `batch = 1`, W4A16 is fastest because decode is bandwidth-bound. At `batch = 128`, decode becomes compute-bound, where **FP8 (W8A8)** outperforms W4A16 because dequantizing 4-bit weights to FP16 adds ALU overhead without speeding up Tensor Cores.
- **Trap 2: Using Speculative Decoding at high batch sizes.** Speculative decoding trades extra compute (verifying `gamma` tokens) to save memory bandwidth. When `batch` is already large (compute-bound), verifying `gamma` tokens slows down the target model!
- **Trap 3: Ignoring KV-cache in VRAM sizing.** A 70B INT4 model takes ~35 GB for weights, leaving ~45 GB on an 80 GB GPU. At 320 KB/token (Llama-3-70B GQA), that 45 GB holds ~140k total tokens across all concurrent requests.

### Practice Plan
1. Run the pure-Python inference simulator:
   ```bash
   python 15_mlops_inference_and_edge_ai/02_inference_vllm_speculative_quant/implementations/inference_simulator.py
   ```
2. Complete `exercises/ex_01_paged_and_speculative.py` and run the verification suite:
   ```bash
   python 15_mlops_inference_and_edge_ai/02_inference_vllm_speculative_quant/exercises/verify_ex_01.py
   ```
