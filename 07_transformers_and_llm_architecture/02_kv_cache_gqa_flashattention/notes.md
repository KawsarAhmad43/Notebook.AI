# 07.02 — KV-Cache VRAM Math, MHA/MQA/GQA/MLA & FlashAttention

## 1. What You Will Learn & Real ML Problem

Suppose you are deploying **Llama-3-70B** (`L=80` layers, `H_q=64` query heads, `d_h=128`) in `bf16` (2 bytes/element) on 2x H100 80 GB GPUs (160 GB total VRAM):
- Model weights take `70B * 2 bytes = 140 GB`. You have **20 GB left** for everything else.
- A single user sends a `32,768`-token prompt, and you want to serve a batch of `B=8` users concurrently.
- If the model used standard Multi-Head Attention (`H_kv = 64`), the KV-cache alone would require **320 GB** — instant Out-Of-Memory (OOM) crash.
- Even with 1 user, if you do *not* cache past Keys and Values during autoregressive generation, generating 1,000 tokens recomputes `Q @ K^T` over all previous tokens at every single step ($O(T^2)$ per step, $O(T^3)$ total).

This topic covers the three innovations that make long-context, high-throughput LLM serving possible: **KV-Caching**, **GQA / MQA / MLA**, and **FlashAttention**.

---

## 2. Watch It Break (Minimal Example)

```python
import torch

# Naive uncached autoregressive loop: recomputing K, V for all past tokens!
# At step t, we run attention on (B, H, t, d_h) even though tokens 0..t-2
# never changed!
B, H, d_h = 1, 8, 128
tokens = torch.randn(B, 1, H * d_h)
for step in range(1, 1024):
    # Simulating growing sequence recomputation: O(step^2) attention work per step
    q = torch.randn(B, H, step, d_h)
    k = torch.randn(B, H, step, d_h)
    scores = q @ k.transpose(-2, -1)  # Allocates (B, H, step, step) EVERY step!
    tokens = torch.cat([tokens, torch.randn(B, 1, H * d_h)], dim=1)
# Total FLOPs across 1024 steps scales as O(T^3)!
# Worse: at T = 16384, a single (1, 32, 16384, 16384) fp16 score matrix = 16 GB!
```

Two distinct bottlenecks hit us:
1. **Uncached decoding** wastes compute and HBM bandwidth recomputing `K` and `V` for old tokens.
2. **Naive attention** materializes the full `(B, H, T, T)` attention matrix in slow GPU HBM memory.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Prefill vs. Decode: Why Decoding is Memory-Bandwidth Bound

LLM inference has two phases:
1. **Prefill (Prompt Processing):** All `T_prompt` tokens are known at once. Matrix multiplications are large `(B * T_prompt, D) @ (D, D)`. The GPU's Tensor Cores stay saturated — **compute-bound**.
2. **Decode (Token-by-Token Generation):** You generate **1 token at a time** (`T_new = 1`). Every layer must load **all model weights** and **the entire KV-cache** from slow HBM (e.g., 3.35 TB/s on H100) into SRAM just to multiply a single vector. Arithmetic intensity is ~1 FLOP/byte — **HBM memory-bandwidth bound**.

---

### B. Exact KV-Cache VRAM Formula

Because causal attention only lets token `t` attend to `0..t`, past Keys and Values never change. We store them once and only compute `(q_t, k_t, v_t)` for the new token:

$$\text{KV\_bytes} = 2 \times L \times H_{kv} \times d_h \times S \times B \times \text{sizeof(dtype)}$$

Where:
- `2`: one tensor for **K**, one tensor for **V**
- `L`: number of transformer layers
- `H_kv`: number of **Key/Value heads** (NOT query heads $H_q$!)
- `d_h`: head dimension (`d_model / H_q`)
- `S`: sequence length (prompt + generated tokens)
- `B`: batch size
- `sizeof(dtype)`: `2` bytes for `fp16`/`bf16`, `1` byte for `fp8`/`int8`

**Worked Example — Llama-3-8B (`L=32, H_q=32, H_kv=8, d_h=128, bf16=2 bytes`):**
- Per token (across all 32 layers, `B=1`):
  $$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072 \text{ bytes} = 128 \text{ KiB/token}$$
- At `S = 8,192` tokens, `B = 1`: `8192 * 128 KiB = 1.0 GiB`.
- If Llama-3-8B had used MHA (`H_kv = 32`), it would take `4.0 GiB` per user — **4x more VRAM**.

---

### C. MHA vs. MQA vs. GQA vs. DeepSeek MLA

```
MHA (H_kv = H_q)         MQA (H_kv = 1)           GQA (H_kv = H_q / G)
Q0 Q1 Q2 Q3              Q0 Q1 Q2 Q3              Q0 Q1   Q2 Q3
│  │  │  │               └─┴──┼──┴─┘              └─┬─┘   └─┬─┘
K0 K1 K2 K3                  K0                     K0      K1
V0 V1 V2 V3                  V0                     V0      V1
(Best quality,           (Smallest cache,         (Sweet spot: 4-8x
 1x KV-cache)             can hurt quality)        smaller cache, ~MHA quality)
```

**DeepSeek Multi-Head Latent Attention (MLA):**
Instead of caching full `(H_kv, d_h)` Keys and Values, MLA projects the hidden state `x` down into a single **low-rank compressed latent vector** $c_{KV} \in \mathbb{R}^{d_c}$ (e.g., `d_c = 512`, compared to `H_q * d_h = 16,384`), and caches **only $c_{KV}$** (plus a tiny decoupled RoPE key). During attention, the up-projection weights can even be absorbed into $W_Q$ and $W_O$, cutting KV-cache by **90%+** while matching or beating MHA!

---

### D. FlashAttention: Tiling + Online Softmax in SRAM

A GPU has two memory tiers that matter here:
- **HBM (VRAM):** Large (80 GB on H100), slow (~3.35 TB/s).
- **SRAM (On-chip shared memory):** Tiny (~20 MB across SMs), ultra-fast (~30+ TB/s).

Standard attention does 3 separate HBM round-trips:
1. Read `Q, K` from HBM -> compute `S = Q @ K^T` -> **write `(B, H, T, T)` to HBM**.
2. Read `S` from HBM -> compute `P = softmax(S)` -> **write `(B, H, T, T)` to HBM**.
3. Read `P, V` from HBM -> compute `O = P @ V` -> write `O` to HBM.

**FlashAttention** keeps `(B, H, T, T)` **out of HBM completely**. It splits `Q` into row blocks and `K, V` into column blocks inside SRAM, and computes exact softmax incrementally using **Online Softmax**:

For each new key/value block `j` with raw scores $S_j$:
1. Local block max: $m_{\text{block}} = \max(S_j)$
2. New running max: $m_{\text{new}} = \max(m_{\text{old}}, m_{\text{block}})$
3. Rescale previous denominator and output by $e^{m_{\text{old}} - m_{\text{new}}}$:
   $$l_{\text{new}} = l_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + \sum e^{S_j - m_{\text{new}}}$$
   $$O_{\text{new}} = O_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + e^{S_j - m_{\text{new}}} V_j$$
4. After all `K, V` blocks finish, divide once: $O = O_{\text{final}} / l_{\text{final}}$.

**Concrete 2-Tile Check:**
Suppose `S = [2.0, 4.0]` split into Tile 1 (`[2.0]`) and Tile 2 (`[4.0]`):
- After Tile 1: `m = 2.0`, `l = e^(2-2) = 1.0`.
- Tile 2 arrives (`m_block = 4.0`): `m_new = max(2.0, 4.0) = 4.0`.
- Rescale Tile 1: `l_new = 1.0 * e^(2-4) + e^(4-4) = e^-2 + 1`.
- Exact same denominator `e^2 + e^4` (scaled by `e^-4`) as global softmax!

---

## 4. Code Walkthrough

1. **[vram_calculator.py](implementations/vram_calculator.py):**
   - `kv_cache_bytes(...)` implements `2 * L * H_kv * d_h * S * B * dtype_bytes`.
   - `mla_cache_bytes(...)` computes `L * (d_c + d_rope) * S * B * dtype_bytes` to show DeepSeek-style compression.
   - `max_batch_size(...)` computes how many concurrent users fit in a remaining VRAM budget.
2. **[kv_cache_gqa.py](implementations/kv_cache_gqa.py):**
   - `repeat_kv(x, n_rep)` broadcasts `(B, H_kv, T, d_h)` to `(B, H_q, T, d_h)` via `expand` + `reshape`.
   - `GroupedQueryAttention.forward(x, past_kv=None, use_cache=False)` handles both full-sequence prefill and 1-token cached decode (`torch.cat([past_k, k], dim=2)`).
   - `tiled_online_softmax_attention(q, k, v, block_size)` demonstrates FlashAttention's exact tiled online softmax math in pure PyTorch.
   - `benchmark_decode()` measures tokens/sec with and without KV-cache.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Confusing `H_q` with `H_kv`:** In GQA (e.g., Llama-3-70B has `H_q=64, H_kv=8`), KV-cache scales with `H_kv = 8`, **not** `64`!
2. **Forgetting the factor of `2`:** Always multiply by `2` for Keys **and** Values (unless using MLA, where `K` and `V` share one compressed latent).
3. **Static allocation vs. PagedAttention:** Pre-allocating `(B, H_kv, max_seq_len, d_h)` wastes 60–80% of VRAM due to internal fragmentation. Production engines (vLLM, SGLang) use **PagedAttention** to allocate KV-cache in small fixed-size blocks (e.g., 16 tokens/block) on demand.
4. **FlashAttention does NOT reduce FLOPs:** It still performs $O(T^2 d)$ FLOPs, but eliminates $O(T^2)$ HBM reads/writes, making attention 2–4x faster and enabling 128K+ contexts.

### Practice Plan
Run the VRAM calculator and GQA KV-cache benchmark:
```bash
python 07_transformers_and_llm_architecture/02_kv_cache_gqa_flashattention/implementations/vram_calculator.py
python 07_transformers_and_llm_architecture/02_kv_cache_gqa_flashattention/implementations/kv_cache_gqa.py
```
Complete `exercises/ex_01_gqa_kv_cache.py` and run verification:
```bash
python 07_transformers_and_llm_architecture/02_kv_cache_gqa_flashattention/exercises/verify_ex_01.py
```
