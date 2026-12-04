# 10.02 — Full FT vs CPT vs LoRA/QLoRA/DoRA & Model Merging

## 1. What You Will Learn & Real ML Problem

Your team wants to adapt Llama-3-70B for medical coding on a single 48 GB A6000 GPU. You try standard AdamW Full Fine-Tuning and hit an instant **Out-Of-Memory (OOM)** crash before step 1 even starts:

- 70B parameters in BF16 = **140 GB** just for model weights.
- Gradients in BF16 = **140 GB**.
- AdamW states (FP32 master weights + `m` + `v`) = **840 GB**.
- Total before activations: **~1.1 TB of VRAM**.

Even if you had a cluster of 16x H100s, storing 10 different 140 GB customer-specific checkpoints in production would cost thousands of dollars per month and blow up your serving cluster's memory.

In this lesson you will master:
- When to choose **RAG** vs **LoRA SFT** vs **Continued Pre-Training (CPT)** vs **Full Fine-Tuning**.
- How **LoRA** freezes $W_0$ and learns tiny low-rank factors $B A$ with zero inference latency after merging.
- How **QLoRA** squeezes 70B weights into ~35 GB using **4-bit NormalFloat (NF4)**, **Double Quantization**, and **Paged Optimizers**.
- How **DoRA** decouples magnitude and direction, and how **SLERP / TIES / DARE** merge multiple fine-tuned models without retraining.

---

## 2. Watch It Break (Minimal Example)

Two common LoRA bugs happen silently: (1) initializing both $A$ and $B$ randomly so the model's initial outputs are corrupted at step 0, or (2) forgetting to freeze $W_0$ / target only `q_proj` and `v_proj`.

```python
# BROKEN LoRA INITIALIZATION
class BrokenLoRALinear(nn.Module):
    def __init__(self, d_in, d_out, r=8):
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=False)
        # Bug 1: Forgot self.base.weight.requires_grad_(False) -> Full FT VRAM!
        self.A = nn.Parameter(torch.randn(r, d_in) * 0.02)
        # Bug 2: B initialized randomly instead of zeros!
        self.B = nn.Parameter(torch.randn(d_out, r) * 0.02)

    def forward(self, x):
        # At step 0, B @ A != 0, injecting random noise into every layer!
        return self.base(x) + (x @ self.A.T @ self.B.T)
```

**Exact failure:**
- Because `B` is non-zero at initialization, `B @ A` perturbs the pretrained hidden states across all 32–80 transformer layers before a single gradient step, destroying pretrained knowledge.
- Because `self.base.weight.requires_grad_(False)` was omitted, PyTorch allocates full `grad` tensors and AdamW momentum/variance states for $W_0$, defeating the entire memory savings of LoRA.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Decision Matrix: RAG vs LoRA SFT vs CPT vs Full FT

| Method | What It Changes | Best For | When NOT to Use |
| :--- | :--- | :--- | :--- |
| **RAG** | Context window only | Fresh facts, private docs, citations | Teaching new style, format, or reasoning patterns |
| **LoRA / QLoRA SFT** | <1% of weights ($B A$) | Style, JSON/tool format, domain chat, multi-tenant adapters | Absorbing millions of raw tokens of new domain knowledge |
| **Continued Pre-Training (CPT)** | All weights on raw text | Deep domain shift (legal, genomics, new programming language) | Small instruction datasets (<10k examples) |
| **Full Fine-Tuning** | 100% of weights | Frontier alignment, max capability when you have 8x+ H100s | Tight VRAM budgets or many per-customer variants |

### B. LoRA Forward Math, Parameter Count & Merging

A standard linear layer computes $y = x W_0^T$ where $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$.
Instead of updating all $d_{\text{in}} \times d_{\text{out}}$ numbers, LoRA freezes $W_0$ and adds a low-rank bypass of rank $r \ll \min(d_{\text{in}}, d_{\text{out}})$:

$$W = W_0 + \frac{\alpha}{r} B A$$

where:
- $A \in \mathbb{R}^{r \times d_{\text{in}}}$ initialized with $A \sim \mathcal{N}(0, \sigma^2)$ (Kaiming uniform in PEFT).
- $B \in \mathbb{R}^{d_{\text{out}} \times r}$ initialized to **all zeros** ($B = 0$), so $\Delta W = 0$ at step 0.
- $\alpha$ is a constant scaling factor (commonly $\alpha = 2r$). Dividing by $r$ keeps the update magnitude roughly invariant when you change $r$.

```
               x  [batch, d_in]
              /                \
             v                  v
    [Frozen W0]             [Trainable A]  (r x d_in)
    (d_out x d_in)               |
             |                   v
             |              [Trainable B]  (d_out x r)
             |                   |  * (alpha / r)
              \                 /
               v               v
              (+) ---------> y  [batch, d_out]
```

**Concrete numbers:** For a Llama-3-8B MLP projection (`d_in = 4096`, `d_out = 14336`) with `r = 16`:
- Full matrix: $4096 \times 14336 = 58{,}720{,}256$ parameters.
- LoRA factors: $r \cdot (d_{\text{in}} + d_{\text{out}}) = 16 \cdot (4096 + 14336) = 294{,}912$ parameters (**0.5%** of full!).

**Zero-overhead serving:** Once training finishes, compute $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$ once offline and discard $A$ and $B$. Inference runs a single matrix multiply with **zero extra latency**.

### C. QLoRA: 4-Bit NormalFloat (NF4), Double Quantization & Paged Optimizers

QLoRA makes 65B/70B fine-tuning fit on a single 48 GB GPU via three tricks:
1. **4-bit NormalFloat (NF4):** Pretrained neural weights follow a zero-mean normal distribution. Uniform 4-bit integers waste bins on extreme tails; NF4 places its 16 quantization levels at exact quantiles of $\mathcal{N}(0, 1)$ so every bin holds an equal expected number of weights. Weights are stored in 4-bit NF4 and dequantized on the fly to BF16 inside the forward/backward matmul.
2. **Double Quantization:** Each block of 64 weights needs a 32-bit `absmax` scale factor (costing $32 / 64 = 0.5$ bits per weight). Double quantization quantizes those `absmax` scales to FP8 in blocks of 256, cutting scale overhead to $0.127$ bits/weight.
3. **Paged Optimizers:** Uses NVIDIA unified memory to page optimizer states (`m`, `v`) to CPU RAM automatically during occasional activation memory spikes (e.g., a sudden long sequence), preventing OOM crashes.

### D. DoRA & Model Merging (SLERP, TIES, DARE)

- **DoRA (Weight-Decomposed LoRA):** Standard LoRA couples weight magnitude and direction updates. DoRA decomposes $W = m \cdot \frac{W_0 + \Delta W}{\|W_0 + \Delta W\|_c}$ where $m \in \mathbb{R}^{d_{\text{out}} \times 1}$ is a trainable magnitude vector and column normalization isolates direction. It consistently closes the accuracy gap between LoRA and Full FT at low ranks.
- **SLERP (Spherical Linear Interpolation):** Interpolates two fine-tuned models along the hypersphere arc rather than a straight line, preserving weight norms.
- **TIES-Merging:** Given multiple task deltas $\tau_k = W_k - W_{\text{base}}$, TIES (1) **Trims** small noisy deltas, (2) **Elects** the majority sign per parameter to resolve interference, and (3) **Merges** only deltas agreeing with the elected sign.
- **DARE:** Randomly drops 90–99% of delta parameters and rescales survivors by $1 / (1 - p)$ before merging, further reducing task interference.

---

## 4. Code Walkthrough

1. **`implementations/lora_from_scratch.py`** (pure Python, zero dependencies):
   - `LoRALinear`: stores frozen `W0 [d_out, d_in]`, `A [r, d_in]`, and zero-initialized `B [d_out, r]`. `sgd_step()` computes exact analytical gradients `grad_B = grad_out^T @ (x @ A^T)` and `grad_A = (grad_out @ B)^T @ x` without touching `W0`. `merge_weights()` folds `(alpha / r) * (B @ A)` into `W0`.
   - `quantize_nf4_block` / `dequantize_nf4_block`: maps weights to the 16 exact `NF4_QUANTILES` levels and measures reconstruction RMSE.
   - `slerp_vectors` and `ties_merge`: implements spherical interpolation and Trim-Elect-Merge on task vectors.

2. **`implementations/lora_qlora_pytorch_peft.py`** (PyTorch + PEFT pattern):
   - `PyTorchLoRALinear` & `PyTorchDoRALinear`: production `nn.Module` implementations with `torch.no_grad()` merging and `< 1e-6` output parity check.
   - `build_production_qlora_configs`: shows the exact `BitsAndBytesConfig` (NF4 + double quant + BF16 compute) and `LoraConfig` targeting all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
- **Trap 1: Targeting only `q_proj` and `v_proj`.** The original LoRA paper only adapted attention `q_proj`/`v_proj`, but modern empirical results (QLoRA paper) show you **must** target all linear layers including MLP projections (`gate_proj`, `up_proj`, `down_proj`) to match Full FT quality.
- **Trap 2: Serving unmerged LoRA in high-throughput production.** Unmerged adapters add an extra matmul per layer. If you only serve one model, always merge! Keep adapters unmerged *only* when serving dozens of per-tenant adapters simultaneously (e.g., vLLM / Punica SGMV kernels).
- **Trap 3: Confusing `r` and `lora_alpha`.** Setting `r = 64` with `lora_alpha = 16` scales updates down by `1/4`, often underfitting. Standard practice is `lora_alpha = 2 * r` (or use `rsLoRA` which scales by $\alpha / \sqrt{r}$ for high ranks).

### Practice Plan
1. Run the pure-Python LoRA, NF4, and merging demo:
   ```bash
   python 10_llm_finetuning_and_alignment/02_lora_qlora_dora_merging/implementations/lora_from_scratch.py
   ```
2. Complete the 4 TODOs in `exercises/ex_01_lora_linear.py` (`__init__`, `forward`, `sgd_step`, `merge`).
3. Verify `< 1e-6` post-merge parity and frozen `W0`:
   ```bash
   python 10_llm_finetuning_and_alignment/02_lora_qlora_dora_merging/exercises/verify_ex_01.py
   ```
