# 07.01 — Modern Decoder Block: Pre-Norm, SwiGLU & RoPE

## 1. What You Will Learn & Real ML Problem

In 2017, the original Transformer used **Post-LayerNorm**, **ReLU** feed-forward networks, and **learned or sinusoidal absolute position embeddings** added to the input tokens. When teams scaled that exact recipe to 32+ layers and long context windows, three things broke in production:

1. **Gradient instability at depth:** In Post-Norm (`LayerNorm(x + Sublayer(x))`), every residual connection passes through a normalization Jacobian on the backward pass. At 24–80 layers, gradients near the output explode while gradients near the input vanish unless you babysit learning-rate warmup.
2. **Dead neurons and suboptimal capacity:** Standard ReLU (`max(0, x)`) zeroes out negative pre-activations permanently, wasting FFN capacity.
3. **Context length walls:** Absolute position embeddings (`nn.Embedding(2048, d_model)`) have no notion of relative distance `(m - n)` and hard-crash or collapse into gibberish if you pass token 2049 at inference time.

Every modern open-weight LLM (Llama-3, Qwen-2.5, Mistral, DeepSeek, Gemma) fixes these three problems with the **Modern Decoder Block**: **Pre-RMSNorm**, **SwiGLU**, and **Rotary Position Embeddings (RoPE)**.

---

## 2. Watch It Break (Minimal Example)

Here is what happens when you naively apply RoPE to **Values (`V`)** as well as Queries (`Q`) and Keys (`K`), or use absolute position embeddings beyond their trained length:

```python
import torch
import torch.nn as nn

# Bug 1: Absolute position embedding hard-crashes past trained context
pos_emb = nn.Embedding(2048, 512)
tokens_pos = torch.arange(2050)  # Inference prompt has 2050 tokens
# pos_emb(tokens_pos) -> IndexError: index out of range in self!

# Bug 2: Rotating V in attention (common interview bug!)
# Suppose token 5 attends to token 2, and we rotated Q, K, AND V:
# Attention score <R_5 q, R_2 k> depends only on (5 - 2) = 3 (GOOD).
# Weighted sum: sum_n alpha_n * (R_n v_n) -> Output is rotated by absolute
# position n, injecting raw position phase into semantic content (BAD!).
```

Rotating `V` injects absolute position phase directly into the residual stream's value representation, breaking translation invariance and hurting downstream layers.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### Architecture Overview: The Modern Decoder Block

```
Input x: (B, T, d_model)
   │
   ├──────────────────────────────────────────┐  (Residual Highway: untouched!)
   ▼                                          │
RMSNorm(x)                                    │
   │                                          │
   ▼                                          │
Project Q, K, V: each (B, H, T, d_head)       │
   ├─► Apply RoPE to Q and K ONLY!            │
   ├─► Causal Attention(Q, K, V)              │
   └─► Output Projection W_o                  │
   │                                          │
   ▼                                          ▼
   + ◄────────────────────────────────────────┘
   │  h: (B, T, d_model)
   ├──────────────────────────────────────────┐  (Residual Highway: untouched!)
   ▼                                          │
RMSNorm(h)                                    │
   │                                          │
   ▼                                          │
SwiGLU: (h @ W_1 * SiLU(h @ W_3)) @ W_2       │
   │                                          │
   ▼                                          ▼
   + ◄────────────────────────────────────────┘
   │
   ▼
Output: (B, T, d_model)
```

Notice the **Residual Highway**: `x` flows straight from input to output through pure additions (`+`). Nothing sits on the main path to attenuate or distort gradients.

---

### Piece 1: Pre-RMSNorm vs. LayerNorm

Standard LayerNorm computes both the mean $\mu$ and variance $\sigma^2$:
$$\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$

Zhang & Sennrich (2019) showed that mean-centering is largely unnecessary when you already have a linear projection before and after. **RMSNorm** drops the mean subtraction and the bias $\beta$:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma$$

**Concrete Example (`d = 4`, `gamma = [1, 1, 1, 1]`, `eps = 1e-6`):**
- Let $x = [2.0, -2.0, 1.0, 1.0]$.
- Mean square: $(4 + 4 + 1 + 1) / 4 = 10 / 4 = 2.5$.
- RMS: $\sqrt{2.5} \approx 1.5811$.
- Normalized: $x / 1.5811 = [1.2649, -1.2649, 0.6325, 0.6325]$.

**Why it matters:** Fewer reductions across the hidden dimension (no mean pass), no $\beta$ parameter to store, and ~10–15% faster fused kernels on GPU. In mixed precision (`bf16`/`fp16`), **always upcast `x` to `float32` before squaring**, then cast back to `bf16` after multiplying by $\gamma$.

---

### Piece 2: SwiGLU Gated MLP

A classic Transformer FFN has two weight matrices: `W_up (d -> 4d)` and `W_down (4d -> d)`, totaling $8d^2$ parameters.

**SwiGLU** replaces that with **three** matrices (`W_1` gate, `W_3` up, `W_2` down) and element-wise gating:

$$\text{SwiGLU}(x) = \left( \text{SiLU}(x W_1) \odot (x W_3) \right) W_2, \quad \text{where } \text{SiLU}(z) = z \cdot \sigma(z)$$

*(Note: some codebases write $(x W_1 \odot \text{SiLU}(x W_3)) W_2$ — the roles of $W_1$ and $W_3$ are symmetric; only the gated branch gets `SiLU`.)*

**Why `hidden_dim = (8/3) * d_model`?**
To match the $8d^2$ parameter budget of a standard $4d$ FFN when using 3 matrices instead of 2:
$$3 \cdot d \cdot d_{\text{ff}} = 8 d^2 \implies d_{\text{ff}} = \frac{8}{3} d$$
In practice, hardware teams round $d_{\text{ff}}$ up to a multiple of `128` or `256` (e.g., `d=4096` gives `10922.67`, rounded to `11008` in Llama-1/2 or `14336` in Llama-3) so Tensor Core matmuls stay aligned.

---

### Piece 3: Rotary Position Embeddings (RoPE)

Instead of adding a position vector $p_m$ to token embedding $x_m$, RoPE **rotates** pairs of dimensions in `Q` and `K` by an angle proportional to the token's position $m$.

Split each head vector $q \in \mathbb{R}^{d_h}$ into $d_h / 2$ 2D pairs $(q_{2j}, q_{2j+1})$. Each pair has a base frequency:
$$\theta_j = \text{base}^{-2j / d_h} \quad (\text{typically } \text{base} = 10{,}000 \text{ or } 500{,}000)$$

At position $m$, pair $j$ is rotated by angle $m \theta_j$:
$$\begin{bmatrix} q'_{2j} \\ q'_{2j+1} \end{bmatrix} = \begin{bmatrix} \cos(m\theta_j) & -\sin(m\theta_j) \\ \sin(m\theta_j) & \cos(m\theta_j) \end{bmatrix} \begin{bmatrix} q_{2j} \\ q_{2j+1} \end{bmatrix}$$

In complex-number notation ($q_j = q_{2j} + i q_{2j+1}$), rotation is just multiplication by $e^{i m \theta_j}$. Therefore, the dot product between query at position $m$ and key at position $n$ is:

$$\langle R_m q, R_n k \rangle = \text{Re}\left(\sum_{j=0}^{d_h/2 - 1} q_j k_j^* e^{i (m - n) \theta_j}\right)$$

**Concrete Example:**
If query is at `m = 5` and key is at `n = 2`, their dot product is **identical** to query at `m = 1005` and key at `n = 1002`, because `5 - 2 = 1005 - 1002 = 3`. Attention scores depend **solely on relative distance `(m - n)`**, while `||R_m q||_2 = ||q||_2` (rotation preserves vector norms).

**Context Extension (NTK-Aware & YaRN):**
- High-frequency pairs (small $j$) rotate fast and track local syntax (1–5 tokens apart).
- Low-frequency pairs (large $j$) rotate slowly and track long-range structure.
- **NTK-aware scaling** increases `base` (e.g., `10,000 -> 500,000` in Llama-3) so low-frequency pairs stretch to cover longer contexts without blurring local token order.
- **YaRN** goes further by partitioning frequencies into three bands (no interpolation for high-freq, smooth ramp for mid-freq, linear interpolation for low-freq) plus an attention temperature scale $\sqrt{1/t}$.

---

## 4. Code Walkthrough (`implementations/modern_block.py`)

Open [modern_block.py](implementations/modern_block.py) and trace the four components:

1. **`RMSNorm`:** Stores a learnable `weight` of shape `(d_model,)`. In `forward(x)`, it casts `x` to `torch.float32`, computes `x.pow(2).mean(dim=-1, keepdim=True)`, multiplies by `torch.rsqrt(var + eps)`, casts back to `x.dtype`, and scales by `self.weight`.
2. **`SwiGLU`:** Computes `multiple_of`-aligned `hidden_dim = int(2 * (4 * d_model) / 3)` if not provided. `forward(x)` runs `F.silu(self.w1(x)) * self.w3(x)` and projects back via `self.w2(...)`.
3. **`RotaryEmbedding` & `apply_rope`:** Precomputes `inv_freq = 1.0 / (base ** (arange(0, head_dim, 2) / head_dim))` in `float32`. For any sequence length `T`, builds `freqs = outer(positions, inv_freq)` and concatenates `[freqs, freqs]` so `cos` and `sin` match `(1, 1, T, head_dim)`. `rotate_half(x)` splits `x` into first half `x1` and second half `x2` and returns `cat([-x2, x1], dim=-1)`, so `x * cos + rotate_half(x) * sin` executes the exact 2D rotation without complex-tensor overhead.
4. **`ModernTransformerBlock`:** Wires `x = x + self.attn(self.attn_norm(x))` and `x = x + self.ffn(self.ffn_norm(x))` with causal masking (`is_causal=True` or upper-triangular `-inf` mask).

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Applying RoPE to `V`:** Never rotate `V`. Only `Q` and `K` are rotated so their inner product encodes `(m - n)`.
2. **FP16/BF16 overflow in RMSNorm & RoPE:** Squaring activations in `fp16` can overflow `65504`, and `cos/sin` at large positions (`m = 128000`) lose precision in `bf16`. Always compute RMSNorm variance and RoPE `cos/sin` in `float32`.
3. **SwiGLU parameter math:** Interviewers love asking *"If `d=4096`, what is the SwiGLU hidden size to match a standard 4x FFN?"* Answer: `(8/3) * 4096 = 10922.67`, rounded to a multiple of 256 (`11008`).
4. **Two equivalent RoPE pairings:** Pairing `(2j, 2j+1)` (interleaved, original RoPE paper) vs. pairing `(j, j + d_h/2)` (half-split, HuggingFace / Llama style) are mathematically identical up to a permutation of weight rows — just never mix the two between training and inference!

### Practice Plan
Run the reference implementation and self-tests:
```bash
python 07_transformers_and_llm_architecture/01_modern_transformer_block/implementations/modern_block.py
```
Then complete the TODOs in `exercises/ex_01_rope_and_block.py` and verify your solution:
```bash
python 07_transformers_and_llm_architecture/01_modern_transformer_block/exercises/verify_ex_01.py
```
