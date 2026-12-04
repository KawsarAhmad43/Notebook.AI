# 07.03 — Mixture-of-Experts (MoE), Mamba SSMs & Scaling Laws

## 1. What You Will Learn & Real ML Problem

Suppose you are architecting a frontier model under three real-world constraints:
1. **Capacity vs. Latency:** A 70B dense model has great world knowledge, but every token must multiply through all 70B parameters. You want 70B-level knowledge at ~12B per-token FLOPs.
2. **Long-Context Memory:** Standard Transformer attention requires a growing KV-cache ($O(T)$ memory per token, $O(T^2)$ prefill FLOPs). At 200K+ tokens, KV-cache dominates VRAM.
3. **Training Budget Allocation:** You have $10^{23}$ FLOPs. Should you train a 20B model on 800B tokens, or an 8B model on 2T tokens?

These three problems are solved by **Mixture-of-Experts (MoE)**, **Selective State-Space Models (Mamba)**, and **Scaling Laws**.

---

## 2. Watch It Break (Minimal Example)

Here is what happens when you train a Top-2 MoE router **without** load balancing:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

router = nn.Linear(32, 4, bias=False)
# Suppose Expert 0 happens to produce slightly lower loss on step 1:
# The optimizer increases logits for Expert 0 -> more tokens go to Expert 0
# -> Expert 0 improves faster -> Experts 1, 2, 3 get ZERO gradients and die!
x = torch.randn(64, 32)
probs = F.softmax(router(x), dim=-1)
top2 = probs.topk(2, dim=-1).indices
# Without aux_loss, usage quickly collapses to e.g. [0.99, 0.01, 0.00, 0.00]
# You paid VRAM for 4 experts, but only 1 expert is actually doing work!
```

This failure mode is called **router collapse**: a rich-get-richer feedback loop where one or two experts monopolize all tokens while the remaining experts never receive gradients.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Sparse Mixture-of-Experts (MoE)

In a standard Transformer, every token passes through the same SwiGLU FFN. In an **MoE layer**, we replace that single FFN with `E` parallel expert FFNs (`Expert_0 ... Expert_{E-1}`), plus a lightweight linear **router** $W_g \in \mathbb{R}^{d \times E}$:

```
Token x: (d_model,)
   │
   ├──► Router: logits = x @ W_g ──► probs = softmax(logits)
   │         │
   │         ▼  Pick Top-K (e.g., K=2 out of E=8)
   │    weights w_1, w_2 (renormalized to sum to 1)
   │
   ├──► [Only Expert i1] ──► * w_1 ──┐
   ├──► [Only Expert i2] ──► * w_2 ──┼──► Sum (+) ──► Output
   └──► [Shared Expert*] ────────────┘   (*DeepSeek style: always active)
```

- **Decoupled Params vs. FLOPs:** Mixtral-8x7B has ~47B total parameters in VRAM, but with `K=2`, each token only activates **~13B parameters** (`N_active`).
- **Shared Experts (DeepSeek-V2/V3):** Keeping 1–2 small experts *always active* for every token lets them absorb universal knowledge (grammar, common patterns), freeing the routed experts to specialize cleanly.

#### Load-Balancing Auxiliary Loss
To prevent router collapse, Switch Transformer / Mixtral add a differentiable balancing penalty:

$$L_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i$$

- $f_i$: **fraction of tokens** actually dispatched to expert $i$ (hard `Top-K` count — non-differentiable).
- $P_i$: **mean router probability** assigned to expert $i$ across the batch (soft `softmax` — differentiable!).
- Why multiply by $E$? When routing is perfectly uniform ($f_i = P_i = 1/E$), $E \sum_{i=1}^E (1/E)^2 = 1.0$. If all tokens collapse onto 1 expert ($f_0 = 1, P_0 \approx 1$), $L_{\text{aux}} \approx \alpha E$.
- **Auxiliary-Free Balancing (DeepSeek-V3):** Instead of an auxiliary loss that can compete with language modeling, DeepSeek adds a per-expert bias `b_i` to routing scores *only during Top-K selection* and nudges `b_i` down if expert `i` is overloaded or up if underloaded.

---

### B. Selective State-Space Models (Mamba) & Hybrid Blocks

Attention compares every token to every past token ($O(T^2)$ prefill, $O(T)$ KV-cache). **State-Space Models (SSMs)** compress the entire past into a fixed-size hidden state $h_t \in \mathbb{R}^{d \times N}$, just like a linear RNN:

$$h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t$$

- **Why "Selective" (Mamba)?** Earlier SSMs (S4) used fixed matrices $A, B, C$, so they could not decide *which* tokens to remember or ignore. Mamba makes step size $\Delta_t$, $B_t$, and $C_t$ **functions of the input $x_t$**:
  - Large $\Delta_t$ $\implies$ forget old state, focus on current token $x_t$.
  - Small $\Delta_t$ $\implies$ ignore $x_t$, preserve old state $h_{t-1}$.
- **Complexity:** $O(1)$ memory and $O(1)$ compute per decode step (no KV-cache growth!), and $O(T)$ parallel scan during training.
- **Hybrid Attention-SSM (Jamba, Zamba, Nemotron-H):** Pure SSMs struggle with exact verbatim recall (e.g., copying a 12-digit UUID from 50K tokens ago) because everything is compressed into fixed state $h_t$. Hybrid architectures interleave 3–7 Mamba layers for every 1 Attention layer, getting both fast long-context throughput and exact recall.

---

### C. Scaling Laws: Chinchilla vs. Inference-Optimal Over-Training

The training compute for a Transformer (or MoE) is approximated by:

$$\text{FLOPs}_{\text{train}} \approx 6 \cdot N_{\text{active}} \cdot D_{\text{tokens}}$$

*(Factor `6` = `2` FLOPs per multiply-accumulate $\times$ `3` for 1 forward + 2 backward passes.)*

1. **Chinchilla Compute-Optimal Rule (Hoffmann et al., 2022):**
   To minimize training loss for a *fixed training FLOP budget*, scale parameters $N$ and tokens $D$ equally:
   $$D \approx 20 \cdot N$$
   *Example:* A 70B dense model is Chinchilla-optimal at $20 \times 70\text{B} = 1.4\text{T}$ tokens.

2. **Inference-Optimal Over-Training (Llama-3 / Gemma-2):**
   Chinchilla ignores **serving cost**. If you serve a model to millions of users, inference FLOPs dwarf training FLOPs. So modern labs deliberately train *smaller* models far past Chinchilla-optimal:
   - **Llama-3-8B** was trained on **15T tokens** ($D / N \approx 1{,}875\times$!) instead of 160B tokens.
   - Result: 8B inference cost with quality rivaling much larger older models.

---

## 4. Code Walkthrough

1. **[moe_layer.py](implementations/moe_layer.py):**
   - `SparseMoEFFN` computes router logits `self.gate(x)`, takes `topk(k)` probabilities, renormalizes weights, and dispatches tokens to each expert (plus an optional `shared_expert`).
   - `aux_loss` computes `n_experts * sum(f_i * P_i)`.
   - `demo_collapse_vs_balanced()` trains a toy Top-2 MoE *without* `aux_loss` (showing skewed expert usage) vs *with* `aux_loss` (showing balanced usage).
2. **[mamba_ssm_toy.py](implementations/mamba_ssm_toy.py):**
   - `SelectiveSSMBlock` implements input-dependent `dt`, `B`, `C`, zero-order hold discretization `A_bar = exp(dt * A)`, and recurrent state updates `h = A_bar * h + B_bar * x`.
   - `print_scaling_table()` compares Chinchilla vs Llama-3-8B training FLOPs.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Omitting load balancing in MoE:** Without `aux_loss` or bias balancing, routers collapse onto 1–2 experts.
2. **Using `N_total` instead of `N_active` in MoE FLOPs:** Training/inference FLOPs scale with `N_active`, while VRAM scales with `N_total`.
3. **Ignoring Expert Parallelism communication:** MoE layers require `All-to-All` token dispatch across GPUs; if your interconnect (PCIe vs NVLink) is slow, communication can erase the FLOP savings.
4. **Pure SSM vs. Hybrid on needle-in-a-haystack:** Know why pure SSMs have fixed-capacity state and why production systems pair them with periodic Attention layers.

### Practice Plan
Run the MoE and SSM/Scaling demos:
```bash
python 07_transformers_and_llm_architecture/03_moe_ssms_and_scaling_laws/implementations/moe_layer.py
python 07_transformers_and_llm_architecture/03_moe_ssms_and_scaling_laws/implementations/mamba_ssm_toy.py
```
Complete `exercises/ex_01_moe_balancing.py` and verify balanced expert utilization:
```bash
python 07_transformers_and_llm_architecture/03_moe_ssms_and_scaling_laws/exercises/verify_ex_01.py
```
