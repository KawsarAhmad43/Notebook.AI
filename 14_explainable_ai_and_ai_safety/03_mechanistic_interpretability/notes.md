# 14.03 — Mechanistic Interpretability (Superposition, SAEs & Logit Lens)

## 1. What You Will Learn & Real ML Problem

Suppose an LLM unexpectedly hallucinates a medical dosage or refuses a benign coding question. You open the MLP weights hoping to find "the sycophancy neuron" or "the Python bracket neuron." Instead, you find that **individual neurons are polysemantic**: Neuron #412 fires on Python `for` loops, French articles, *and* DNA base pairs.

Why? Because a neural network has far more concepts to represent ($N \approx 10^6+$) than it has dimensions ($d_{\text{model}} \approx 4096$). To pack $N \gg d_{\text{model}}$ concepts into a small vector space, models use **superposition**—storing features as *almost-orthogonal directions* rather than aligned with single coordinate axes.

Mechanistic interpretability gives you tools to reverse-engineer these circuits:
1. **Sparse Autoencoders (SAEs)** to disentangle polysemantic activations into monosemantic dictionary features.
2. **Logit Lens** to watch the model's next-token prediction evolve layer by layer.
3. **Activation Patching (Causal Tracing)** to prove *which* layer or attention head causally drives a specific output.

---

## 2. Watch It Break (Minimal Example)

How can 5 distinct concepts live inside a 2-dimensional vector $(h_0, h_1)$? When concepts are **sparse** (rarely active at the same time), a model packs them as 5 evenly spaced unit vectors at $72^\circ$ intervals (a regular pentagon) in $\mathbb{R}^2$:

```python
import math

# 5 features packed into d_model = 2 dimensions (72 degrees apart)
dirs = [(math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5)) for k in range(5)]

# Suppose Feature 0 is active (strength 1.0): h = dirs[0] = (1.0, 0.0)
# Suppose Feature 1 is active (strength 1.0): h = dirs[1] = (0.309, 0.951)
# Suppose Feature 4 is active (strength 1.0): h = dirs[4] = (0.309, -0.951)
# Look at coordinate neuron h[0]: it fires for Feature 0 (1.0), Feature 1 (0.31), AND Feature 4 (0.31)!
# Look at coordinate neuron h[1]: it fires positively for Feature 1 (+0.95) and negatively for Feature 4 (-0.95)!
# NEITHER coordinate axis (h[0] or h[1]) corresponds to a single concept!
```

Reading raw neurons `h[0]` and `h[1]` fails completely because concepts are non-orthogonal directions in superposition.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Linear Representation Hypothesis & Superposition
- **Linear Representation Hypothesis:** High-level concepts (e.g., "is French", "is JSON key", "refusal") correspond to linear *directions* $d_i \in \mathbb{R}^{d_{\text{model}}}$ in the residual stream.
- **Superposition:** In $d$ dimensions, you can only fit $d$ strictly orthogonal vectors. However, by the Johnson-Lindenstrauss lemma, you can fit **exponentially many** $\epsilon$-orthogonal vectors ($|d_i^\top d_j| \le \epsilon$). As long as features are **sparse** (only $k \ll N$ active per token), interference $\epsilon$ is tiny and easily suppressed by a ReLU threshold.

### B. Sparse Autoencoders (SAEs): Unpacking Superposition
An SAE takes a residual stream vector $x \in \mathbb{R}^{d_{\text{model}}}$ and maps it to a **much wider** hidden dictionary $f \in \mathbb{R}^{d_{\text{dict}}}$ (e.g., $4\times$ to $64\times$ wider), forcing $f$ to be sparse so each dictionary slot recovers one monosemantic feature:

```text
Residual x [d_model]
   |
   v  Center & Encode: f = ReLU( W_enc @ (x - b_dec) + b_enc )
Sparse Latents f [d_dict]   (e.g. d_dict = 8 * d_model; most entries == 0!)
   |
   v  Decode (unit-norm columns in W_dec): x_hat = W_dec @ f + b_dec
Reconstruction x_hat [d_model]
```

**SAE Training Loss:**
$$\mathcal{L}_{\text{SAE}}(x) = \underbrace{\|x - \hat{x}\|_2^2}_{\text{Reconstruction fidelity}} + \lambda \underbrace{\|f\|_1}_{\text{Sparsity penalty}}$$

- **Why constrain columns of $W_{\text{dec}}$ to unit norm ($\|W_{\text{dec}, :, j}\|_2 = 1$)?** Without this constraint, the SAE can cheat the L1 penalty by shrinking $f_j \to f_j / 100$ and multiplying $W_{\text{dec}, :, j} \to 100\,W_{\text{dec}, :, j}$, leaving $\hat{x}$ unchanged while driving $\|f\|_1 \to 0$!
- **Dead features:** If a dictionary neuron's bias or weights drift so it never fires ($f_j = 0$ on all inputs), it gets zero gradient. Production SAEs track dead-neuron rates and re-initialize dead slots toward high-loss residual vectors.

### C. Logit Lens
In a Transformer, every layer updates the **residual stream** $h_l \in \mathbb{R}^{B \times T \times d_{\text{model}}}$ by adding attention and MLP outputs: $h_l = h_{l-1} + \text{Attn}_l + \text{MLP}_l$. Because the final layer simply applies `LayerNorm` and multiplies by the unembedding matrix $W_U \in \mathbb{R}^{d_{\text{model}} \times V}$, we can apply `LayerNorm` $+ W_U$ to *any intermediate layer* $h_l$:

$$\text{Logits}_l = \text{LayerNorm}(h_l)\, W_U \in \mathbb{R}^{B \times T \times V}$$

This reveals *when* the model forms its answer: early layers often predict generic syntax, middle layers surface broad topics, and late layers sharpen onto the exact target token.

### D. Activation Patching (Causal Tracing)
Logit Lens is correlational; **Activation Patching** proves causality:
1. Run a **clean prompt** (e.g., `"The Eiffel Tower is in"` $\to$ `"Paris"`) and cache residual states $h_l^{\text{clean}}$.
2. Run a **corrupted prompt** (e.g., `"The Colosseum is in"` $\to$ `"Rome"`), recording baseline logit difference $\Delta_{\text{corrupt}} = \text{logit}(\text{"Paris"}) - \text{logit}(\text{"Rome"})$.
3. Re-run the corrupted prompt, but **overwrite (patch)** layer $l$'s activation at token position $t$ with $h_{l,t}^{\text{clean}}$.
4. Measure how much of the clean logit difference is restored. If patching layer $l$ jumps recovery from $0\%$ to $85\%$, layer $l$ is causally responsible for routing that fact.

---

## 4. Code Walkthrough

1. `implementations/pure_python_sae_and_logit_lens.py` (zero dependencies):
   - Generates sparse synthetic data from $N = 5$ ground-truth features packed into $d_{\text{model}} = 2$ dimensions.
   - `SparseAutoencoderPure`: Implements encoder `ReLU(W_enc (x - b_dec) + b_enc)`, decoder `W_dec f + b_dec`, exact L2 + L1 loss gradients via backprop, and unit-norm column projection on `W_dec`.
   - `logit_lens_trace(...)`: Projects intermediate 3-layer residual vectors through a unembedding matrix $W_U$ + softmax to print top-token probabilities at layers 0, 1, 2.
   - `activation_patch_trace(...)`: Runs clean, corrupted, and layer-patched forward passes to pinpoint which layer causally flips the output logit.

2. `implementations/pytorch_minigpt_mechinterp.py` (production PyTorch):
   - `SparseAutoencoder(nn.Module)`: Clean PyTorch SAE with `normalize_decoder_()`, dead-feature fraction tracking, and L1 sparsity coefficient.
   - `LogitLens`: Forward-hook collector that attaches to Transformer blocks of a Mini-GPT style model and computes `softmax(ln_f(h_l) @ lm_head.T)` per layer.
   - `activation_patch(...)`: Hook-based causal patching across layers.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Rules of Thumb
- **SAE expansion factor:** Start with $4\times$ to $16\times$ `d_model` and tune $\lambda$ to target an L0 sparsity (average active features per token) of $15$–$50$ while keeping explained variance $> 85\%$.
- **Always normalize $W_{\text{dec}}$ columns** after every optimizer step (or project gradients orthogonal to $W_{\text{dec}}$ columns).
- **Use Tuned Lens** when standard Logit Lens fails on early layers due to rotation/scaling differences between intermediate layers and the final layer.

### Common Interview Traps
- **Trap 1:** *"Each MLP neuron represents one human-interpretable concept."* False—superposition makes individual neurons polysemantic.
- **Trap 2:** *"We can train an SAE with L1 penalty without normalizing decoder weights."* False—the model will collapse $f \to 0$ and blow up $W_{\text{dec}} \to \infty$ to zero out L1 without changing reconstruction.
- **Trap 3:** *"Logit Lens proves layer 3 computed the answer."* False—Logit Lens only shows what is *linearly readable* at layer 3; Activation Patching is required to prove causal necessity.

### Practice Plan
1. Run the pure-Python SAE, Logit Lens, and Activation Patching demo:
   `python 14_explainable_ai_and_ai_safety/03_mechanistic_interpretability/implementations/pure_python_sae_and_logit_lens.py`
2. Complete the 4 `TODO` functions in `exercises/ex_01_logit_lens_and_sae.py`.
3. Verify your solution:
   `python 14_explainable_ai_and_ai_safety/03_mechanistic_interpretability/exercises/verify_ex_01.py`
