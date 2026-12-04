# 06.04 — Scaled Dot-Product Attention & Causal Masking

## 1. What You Will Learn & Real ML Problem

In `06.03`, we saw why RNNs stall GPUs ($O(T)$ sequential steps) and lose long-range information inside a single fixed-size hidden vector $h_T$.

**Attention** replaces that sequential bottleneck with a single parallel matrix operation where every token directly queries every other token in **$O(1)$ path length**. It is the core kernel inside every LLM, Vision-Language Model (VLM), and Diffusion Cross-Attention block.

Yet two subtle bugs trip up engineers implementing attention for the first time:
1. Forgetting the $1/\sqrt{d_k}$ scaling factor, which silently kills gradients when $d_k$ is large.
2. Applying the causal mask *after* Softmax instead of *before* Softmax, which leaks future tokens and breaks probability normalization.

---

## 2. Watch It Break (Minimal Example)

```python
# Bug 1: Masking AFTER Softmax leaks future tokens!
# Suppose token 0 has raw scores [1.0, 1.0, 10.0] (huge score on future token 2).
#
# If you run Softmax FIRST:
#   softmax([1.0, 1.0, 10.0]) -> [0.0001, 0.0001, 0.9998]
# Then zero out the future positions:
#   [0.0001, 0.0, 0.0]   <-- Does NOT sum to 1! Token 0's output shrinks to 0.0001 * V[0]!
#
# Correct order: add -inf BEFORE Softmax:
#   softmax([1.0, -inf, -inf]) -> [1.0, 0.0, 0.0]   <-- Exact, sums to 1.0, zero leakage!
```

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. From Bahdanau Additive Attention to Scaled Dot-Product

Bahdanau (2014) computed alignment scores with a small MLP: $v^\top \tanh(W_1 q + W_2 k)$. That worked, but couldn't be reduced to a single batched matrix multiply (`GEMM`).

Vaswani et al. (2017) replaced the MLP with a **dot product** between Queries ($Q$), Keys ($K$), and Values ($V$):

$$\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

Track every tensor shape for batch size $B$, heads $H$, sequence length $T$, and head dimension $d_k$:

```text
Q: (B, H, T, d_k)   @   K^T: (B, H, d_k, T)   ──►   Scores: (B, H, T, T)
                                                          │
                                                    / sqrt(d_k) + M
                                                          │
                                                          ▼
Output: (B, H, T, d_v)  ◄──  @ V: (B, H, T, d_v)  ◄──  Weights: (B, H, T, T)
```

### B. Why $1/\sqrt{d_k}$ Is Mathematically Mandatory

Suppose $q, k \in \mathbb{R}^{d_k}$ have independent entries with mean $0$ and variance $1$. Their dot product is:

$$q \cdot k = \sum_{i=1}^{d_k} q_i k_i$$

- Each product $q_i k_i$ has mean $0$ and variance $1$.
- Summing $d_k$ independent terms gives **variance $= d_k$** (standard deviation $= \sqrt{d_k}$).

At $d_k = 1024$, raw dot products swing between $-64$ and $+64$. Feeding $[-30, +35, -10]$ into Softmax produces `[0.0, 1.0, 0.0]`—a **saturated one-hot vector**.
Look at the Softmax Jacobian $J_{ij} = p_i(\delta_{ij} - p_j)$: when $p = [0, 1, 0]$, every single entry of $J$ is $0$! Gradients vanish to zero.

Dividing by $\sqrt{d_k}$ resets the variance back to **1.0**, keeping Softmax in its smooth, high-gradient regime.

### C. Causal Masking vs. Padding Masks

- **Causal Mask (Decoder / Autoregressive LLMs):** Token $i$ can only attend to tokens $j \le i$. We add an upper-triangular matrix $M$ with $0$ on/below the diagonal and $-\infty$ strictly above it *before* Softmax (`e^{-inf} = 0`).
- **Padding Mask (Variable-length batches):** Shorter sequences in a batch are padded with `<PAD>`. Their key columns get $-\infty$ *before* Softmax so real tokens never attend to garbage pad embeddings.

---

## 4. Code Walkthrough

1. **`implementations/attention_from_scratch.py`** (pure Python):
   - `scaled_dot_product_attention(Q, K, V, mask, scale)`: Computes $Q K^\top$, scales by $1/\sqrt{d_k}$ when `scale=True`, adds `mask` before calling `softmax_row`, then multiplies by `V`.
   - `softmax_jacobian_frobenius_norm(probs)`: Computes $\|J\|_F = \sqrt{\sum_{i,j} (p_i(\delta_{ij} - p_j))^2}$.
   - `demonstrate_scaling_vs_saturation(d_k=1024)`: Empirically compares the Jacobian norm with and without $1/\sqrt{d_k}$ scaling.
   - `demonstrate_causal_mask_bug()`: Contrasts pre-softmax `-inf` masking against the post-softmax zeroing bug.
2. **`implementations/attention_pytorch.py`** (PyTorch):
   - `manual_sdpa(q, k, v, attn_mask, is_causal)`: Reference `(B, H, T, d_k)` implementation using `torch.triu(..., diagonal=1)` and `masked_fill(..., float("-inf"))`.
   - `MultiHeadAttention`: Projects `x` to `Q, K, V` with one fused `3 * d_model` linear layer, reshapes to `(B, H, T, d_head)`, and calls `F.scaled_dot_product_attention` (which dispatches to FlashAttention on CUDA).
   - `verify_pytorch_attention()`: Checks exact numerical parity against `F.scaled_dot_product_attention` and runs `torch.autograd.gradcheck` in `float64`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Practical Rules of Thumb
- **Quadratic memory in naive attention:** Materializing the `(B, H, T, T)` attention matrix takes $O(T^2)$ VRAM. At $T = 32\text{k}$, `32768^2 * 2 bytes` is **2.1 GB per head per batch item**! Production systems use **FlashAttention** (`F.scaled_dot_product_attention`), which tiles $Q, K, V$ in GPU SRAM and never materializes the $T \times T$ matrix in HBM.
- **FP16/BF16 `-inf` gotcha:** Never use `-1e9` in FP16 (max negative is `-65504`, so `-1e9` overflows); always use `float("-inf")` or `torch.finfo(scores.dtype).min`.

### Common Interview Traps
1. **Masking after Softmax:** Causes probability rows not to sum to 1 and leaks future context into normalization denominators. Always add `-inf` *before* Softmax.
2. **Why $1/\sqrt{d_k}$ instead of $1/d_k$:** Because the standard deviation of a sum of $d_k$ unit-variance variables is $\sqrt{d_k}$, not $d_k$. Dividing by $d_k$ would shrink variance to $1/d_k$ and collapse scores toward uniform $1/T$.

### Practice Plan
```powershell
python 06_nlp_and_sequence_models\04_attention_from_scratch\implementations\attention_from_scratch.py
```
Then complete `exercises/ex_01_scaled_attention_grad.py` and verify:
```powershell
python 06_nlp_and_sequence_models\04_attention_from_scratch\exercises\verify_ex_01.py
```
