# 04.02 — Custom nn.Module Design, Activations, Init & muP Scaling

## 1. What You Will Learn & Real ML Problem

Suppose you build a 30-layer neural network with hidden width $d = 512$, initialize weights with standard normal `N(0, 1)`, and press train. On step 1, your loss immediately prints `NaN` — or worse, it stays frozen at `2.302` (random guessing on 10 classes) forever with zero gradient flow.

Why? Because multiplying a signal through 30 linear layers compounds variance **exponentially**. If each layer multiplies variance by $512$, after 30 layers the signal is $512^{30} \approx 10^{81}$ (`inf` / `NaN` in float32). If each layer shrinks variance by $0.5$, after 30 layers the signal is $0.5^{30} \approx 10^{-9}$ (dead gradients).

Even after fixing initialization, frontier labs hit a second scaling wall: you tune your learning rate on a cheap 40M-parameter proxy model (`width = 512`), then scale up 4x (`width = 2048`) for the $1M+ training run — and the 2048-wide model diverges! **Maximal Update Parametrization (muP)** solves this so optimal hyperparameters transfer unchanged from 50M to 70B+ models.

---

## 2. Watch It Break (Minimal Example)

Here is a 30-layer ReLU network initialized with `N(0, 1)` vs. `N(0, 0.01)` vs. Kaiming init (`std = sqrt(2 / 512)`). Notice what happens to the activation standard deviation after 30 matrix multiplies:

```python
import math, random

def simulate_30_layers(init_std: float, width: int = 512, layers: int = 30) -> float:
    x = [random.gauss(0.0, 1.0) for _ in range(width)]
    for _ in range(layers):
        # y_j = ReLU(sum_i x_i * w_ij)
        next_x = []
        for _ in range(width):
            dot = sum(xi * random.gauss(0.0, init_std) for xi in x)
            next_x.append(max(0.0, dot))
        x = next_x
        if any(math.isinf(v) or math.isnan(v) for v in x):
            return float("inf")
    return (sum(v * v for v in x) / width) ** 0.5

print("N(0, 1.0)  :", simulate_30_layers(1.0))               # -> inf (explodes!)
print("N(0, 0.01) :", simulate_30_layers(0.01))              # -> ~1e-26 (collapses!)
print("Kaiming    :", simulate_30_layers((2 / 512) ** 0.5))  # -> ~1.0 (preserved!)
```

**Why it broke:** Each output neuron sums `width = 512` independent terms $x_i W_{ij}$. For independent zero-mean variables, variances add:
$$\text{Var}(y_j) = \text{fan\_in} \cdot \text{Var}(x) \cdot \text{Var}(W)$$
When `init_std = 1.0`, every layer multiplies variance by $512$. After 30 layers, $\text{Var} = 512^{30}$, overflowing float32. When `init_std = 0.01`, every layer multiplies variance by $512 \times 0.0001 = 0.0512$, shrinking the signal to zero.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### Activation Functions: Saturation vs. Smooth Gates
1. **Sigmoid / Tanh:** Squash values into $(0, 1)$ or $(-1, 1)$. For $|z| > 3$, the slope $\sigma'(z) \approx 0$ (**saturation**), killing gradients in deep networks.
2. **ReLU ($\max(0, x)$):** Unbounded on the positive side (no saturation), slope $1$ for $x > 0$, $0$ for $x \le 0$. Kills half the variance, and can suffer from "dead ReLUs" if a neuron's pre-activation stays negative for all inputs.
3. **GELU / SiLU (Swish):** $x \cdot \sigma(x)$ (SiLU) or $x \cdot \Phi(x)$ (GELU). Smooth, non-monotonic near $0$, avoids dead-neuron cliffs, and is the standard in modern Transformers (GPT, LLaMA uses SwiGLU).

### Xavier (Glorot) vs. Kaiming (He) Variance Math
Let $y = W x$ where $x \in \mathbb{R}^{d_{\text{in}}}$, $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, and $W_{ij}$ has mean $0$ and variance $\sigma_W^2$. Assuming $x_i$ and $W_{ij}$ are independent with zero mean:
$$\text{Var}(y_j) = \sum_{i=1}^{d_{\text{in}}} \text{Var}(W_{ji} x_i) = d_{\text{in}} \cdot \sigma_W^2 \cdot \mathbb{E}[x_i^2]$$

- **Linear / Tanh (Xavier / Glorot):** Near zero, $\tanh(z) \approx z$, so there is no variance halving. To keep $\text{Var}(y) = \text{Var}(x)$ forward and $\text{Var}(\nabla x) = \text{Var}(\nabla y)$ backward:
  $$\sigma_W^2 = \frac{1}{\text{fan\_in}} \quad \text{or} \quad \frac{2}{\text{fan\_in} + \text{fan\_out}}$$
- **ReLU (Kaiming / He):** ReLU zeroes out all negative pre-activations (half the symmetric distribution), which cuts $\mathbb{E}[\text{ReLU}(y)^2] = \frac{1}{2} \text{Var}(y)$. To compensate for that factor of $\frac{1}{2}$, we double the weight variance:
  $$\text{Var}(W) = \frac{2}{\text{fan\_in}} \implies \text{std}(W) = \sqrt{\frac{2}{\text{fan\_in}}}$$

### Residual Scaling ($1/\sqrt{2L}$)
In a Transformer or ResNet with $L$ residual blocks, each block adds a branch to the residual stream:
$$x_{l+1} = x_l + f_l(x_l)$$
If $\text{Var}(x_0) = 1$ and each residual branch $f_l(x_l)$ also has unit variance, then after $L$ blocks (e.g., $L = 32$ layers, 64 attention+MLP sub-blocks):
$$\text{Var}(x_L) = 1 + 2L$$
To keep the residual stream variance $O(1)$ regardless of depth $L$, GPT-2 / LLaMA scale the output projection of each residual branch by $\frac{1}{\sqrt{2L}}$ so each branch contributes $\frac{1}{2L}$ variance, summing to $1 + 2L \cdot \frac{1}{2L} = 2$.

```text
Standard Residual Stream (explodes with depth L):
  Var=1 ──[+ f_1 (Var=1)]──> Var=2 ──[+ f_2 (Var=1)]──> ... ──> Var = 1 + 2L

Scaled Residual Stream (1/sqrt(2L) on output projections):
  Var=1 ──[+ f_1 (Var=1/2L)]──> Var=1+1/2L ──> ... ──> Var = 2 (constant with L!)
```

### Custom `nn.Module` Composition & Shape Assertions
In production PyTorch, every custom `nn.Module`:
1. Declares submodules cleanly in `__init__` (never in `forward`).
2. Uses explicit shape assertions (`assert x.shape[-1] == self.d_model`) or `einops`-style comments `(B, T, D)` so silent broadcasting bugs cannot slip through.
3. Applies custom `self.apply(self._init_weights)` in `__init__`, explicitly scaling residual output projections (`c_proj` / `w_out`) by $\frac{1}{\sqrt{2 \cdot \text{n\_layers}}}$.

### muP (Maximal Update Parametrization) Width-Scaling Intuition
Why does Standard Parametrization (SP) break when you scale width $d$ from $512$ to $2048$?
Consider one gradient step on $y = W x$ where $W \in \mathbb{R}^{d \times d}$:
- In SP, $W \sim \mathcal{N}(0, 1/d)$ and $\eta$ is constant.
- The update $\Delta W = -\eta \nabla_W L$. Because $\nabla_W L = (\nabla_y L) x^T$ sums over the width, changing width $d \to 4d$ changes the magnitude of $\Delta y = (\Delta W) x$ relative to $y$.
- In SP with AdamW, $\Delta W_{ij} \approx \pm \eta$ (elementwise sign), so $\Delta y = \Delta W x$ has standard deviation $\propto \eta \cdot \sqrt{d}$ — **it grows with width!** At $d = 2048$, the activation update explodes unless you shrink $\eta$.
- **muP** sets per-layer init variance and learning rate scaling with width multiplier $m = d / d_{\text{base}}$:
  - **Input weights** ($d_{\text{in}} \to d$): init $\propto 1/\sqrt{d_{\text{in}}}$, Adam LR $\propto 1$ (constant).
  - **Hidden weights** ($d \to d$): init $\propto 1/\sqrt{d}$, Adam LR $\propto 1/d$ (or $1/m$).
  - **Output / Readout weights** ($d \to d_{\text{out}}$): init $\propto 1/d$ (or $0$), Adam LR $\propto 1/d$ (or $1/m$).

With muP, $\Delta y$ stays $\Theta(1)$ at *any* width $d$, so the optimal learning rate found on a 40M proxy model transfers directly to a 70B model.

---

## 4. Code Walkthrough

Inside `implementations/`, you have two files:

1. **`implementations/init_variance_monitor.py`** (zero external dependencies):
   - Simulates signal propagation (mean & variance) across 30 layers for `N(0, 1)`, `Xavier`, and `Kaiming` initializations, plus residual stream scaling with and without $1/\sqrt{2L}$.
   - Prints a layer-by-layer variance table so you can watch explosion, collapse, and preservation numerically.

2. **`implementations/custom_residual_mlp.py`** (PyTorch `nn.Module` patterns):
   - Defines `SwiGLUBlock` and `ResidualMLP` with explicit shape checks `(B, D)`, Kaiming/Xavier init, $1/\sqrt{2L}$ residual output scaling, and an optional muP parameter-group helper (`get_mup_param_groups`) that scales hidden/output LR by $1/\text{width\_mult}$.
   - Gracefully reports if PyTorch is not installed so `py_compile` and reading work in any environment.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Scaling hidden width 4x while keeping the same Standard Parametrization LR:** In AdamW, hidden layer updates scale as $\eta \sqrt{d}$. Increasing width 4x without scaling hidden LR by $1/4$ (muP) causes training instability.
2. **Using Xavier init with ReLU:** Under-scales variance by $2\times$ per layer; over 30 layers, $0.5^{30} \approx 10^{-9}$ kills the signal.
3. **Forgetting $1/\sqrt{2L}$ on residual output projections:** Causes residual stream variance to grow linearly with depth $L$, destabilizing deep Transformers before LayerNorm/RMSNorm can compensate.

### Practice Plan
```bash
python 04_deep_learning_and_model_making/02_custom_architectures_and_init/implementations/init_variance_monitor.py
python 04_deep_learning_and_model_making/02_custom_architectures_and_init/exercises/verify_ex_01.py
```
In `exercises/ex_01_init_variance.py`, you will implement `kaiming_std`, `xavier_std`, and `residual_scale`, and verify that your 30-layer ReLU network preserves unit variance within `[0.2, 5.0]` while `N(0, 1)` explodes.
