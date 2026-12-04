# 04.03 — SGD+Momentum, Adam, AdamW & LR Schedules

## 1. What You Will Learn & Real ML Problem

Imagine training a Transformer on a steep, narrow loss valley ("ravine"): the loss changes sharply along the attention-logit direction (gradient $\approx 10.0$) and very gently along the embedding direction (gradient $\approx 0.001$).
- **Vanilla SGD** uses one global learning rate $\eta$: if $\eta$ is big enough to move the `0.001` direction, it oscillates wildly and explodes along the `10.0` direction.
- **Adam** divides each parameter's step by its own running gradient scale $\sqrt{\hat{v}_t}$, automatically shrinking steps in steep directions and boosting steps in flat directions.

But for years, practitioners noticed something strange: **Adam with L2 regularization generalized worse than SGD with weight decay**. Why? Because putting L2 penalty $\frac{\lambda}{2}\|w\|^2$ inside the loss adds $\lambda w_t$ to the gradient $g_t$, which then gets **divided by $\sqrt{\hat{v}_t}$**! Large-gradient weights got almost no regularization, while small-gradient weights got over-regularized. **AdamW (Decoupled Weight Decay)** fixes this by applying weight decay *outside* the adaptive denominator.

---

## 2. Watch It Break (Minimal Example)

Here is why L2 regularization inside Adam ("Adam + L2") is **not** equivalent to AdamW ("Decoupled Weight Decay"):

```python
# Compare one step on two weights with the same magnitude w = 10.0,
# but different gradient scales: g_steep = 100.0, g_flat = 0.01.
w_steep, w_flat = 10.0, 10.0
lr, wd, eps = 0.01, 0.1, 1e-8

# BROKEN (L2-in-Adam): wd * w is added to the gradient BEFORE dividing by sqrt(v)
g_steep_l2 = 100.0 + wd * w_steep  # 101.0
g_flat_l2  = 0.01  + wd * w_flat   # 1.01  (decay dominates the true gradient!)
# After 1 step (approx m_hat / sqrt(v_hat) ~= sign(g)):
# Both weights shrink by ~lr * 1.0 = 0.01 regardless of wd * w!
# Worse: if g_steep = 100.0, wd * w = 1.0 is divided by sqrt(v) ~= 100 -> 0.01x decay!

# FIXED (AdamW): weight decay is decoupled from sqrt(v)
# Both weights shrink by the exact same fraction: w <- w * (1 - lr * wd) - lr * step
decay_factor = 1.0 - lr * wd  # 0.999 for BOTH steep and flat weights!
```

**Why it broke:** In L2-in-Adam, the penalty term $\lambda w_t$ enters both $m_t$ and $v_t$, so $\frac{\lambda w_t}{\sqrt{v_t}}$ shrinks the regularization effect on any parameter with large historical gradients. Decoupling weight decay restores uniform exponential shrinkage $w_{t+1} = (1 - \eta \lambda) w_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### From SGD+Momentum to AdamW
1. **SGD + Momentum:** Smooths noisy gradients with an exponential moving average (EMA) of velocity ($\beta \approx 0.9$):
   $$v_t = \beta v_{t-1} + g_t, \qquad w_{t+1} = w_t - \eta v_t$$
2. **RMSProp:** Tracks the EMA of *squared* gradients ($\beta_2 \approx 0.999$) to normalize step sizes per coordinate:
   $$s_t = \beta_2 s_{t-1} + (1 - \beta_2) g_t^2, \qquad w_{t+1} = w_t - \frac{\eta}{\sqrt{s_t} + \epsilon} g_t$$
3. **Adam (Adaptive Moment Estimation):** Combines Momentum ($m_t$, 1st moment) and RMSProp ($v_t$, 2nd moment), plus **bias correction** because $m_0 = 0, v_0 = 0$ start biased toward zero at $t=1, 2, \dots$:
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad \hat{m}_t = \frac{m_t}{1 - \beta_1^t}$$
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
4. **AdamW (Decoupled Weight Decay):**
   $$w_{t+1} = w_t - \eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda w_t \right)$$

Let's plug in concrete numbers for step $t = 1$ with $w_0 = 2.0$, $g_1 = 0.5$, $\eta = 0.01$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\lambda = 0.1$, $\epsilon = 10^{-8}$:
- $m_1 = 0.9(0) + 0.1(0.5) = 0.05 \implies \hat{m}_1 = \frac{0.05}{1 - 0.9} = 0.5$
- $v_1 = 0.999(0) + 0.001(0.25) = 0.00025 \implies \hat{v}_1 = \frac{0.00025}{1 - 0.999} = 0.25$
- Adaptive step: $\frac{\hat{m}_1}{\sqrt{\hat{v}_1} + \epsilon} = \frac{0.5}{0.5} = 1.0$
- Weight decay term: $\lambda w_0 = 0.1 \times 2.0 = 0.2$
- Update: $w_1 = 2.0 - 0.01 \times (1.0 + 0.2) = 1.988$

Notice how **bias correction** turned $m_1 = 0.05$ and $v_1 = 0.00025$ into exact $\hat{m}_1 = 0.5$ and $\hat{v}_1 = 0.25$ on step 1. Without bias correction, step 1 would have jumped by $\frac{0.05}{\sqrt{0.00025}} = 3.16\times$ too much!

### Learning Rate Schedules & Gradient Clipping
```text
LR
 ^
 |     /‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾\          <-- WSD: Warmup -> Stable -> Decay
 |    /                    \
 |   /   Cosine Decay       \
 |  /                        \___
 +----------------------------------> Step
   0   warmup              total_steps
```

- **Linear Warmup:** Starts LR at $0 \to \eta_{\max}$ over the first $1\%\text{--}5\%$ of steps. Prevents early Adam variance estimates ($v_t$) from causing huge unstable steps on random weights.
- **Cosine Decay:** Smoothly anneals $\eta$ from $\eta_{\max}$ down to $\eta_{\min}$ (typically $0.1 \eta_{\max}$):
  $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\pi \frac{t - T_w}{T_{\text{total}} - T_w}\right)\right)$$
- **WSD (Warmup-Stable-Decay):** Holds $\eta_{\max}$ constant during the stable phase, then decays rapidly at the end (e.g., last 10–20% of tokens). Used in modern LLM pretraining because you can extend training or branch checkpoints without knowing $T_{\text{total}}$ upfront.
- **Global Gradient Norm Clipping (`max_norm = 1.0`):** Compute $G = \sqrt{\sum_p \|g_p\|_2^2}$. If $G > 1.0$, multiply *all* gradients by $\frac{1.0}{G}$ **before** `optimizer.step()`. Preserves gradient direction while preventing rare bad batches from spiking $v_t$.

---

## 4. Code Walkthrough

Inside `implementations/`, you have two files:

1. **`implementations/adamw_and_schedules.py`** (pure Python, zero external dependencies):
   - Implements `AdamW` from scratch with per-parameter `m` and `v` state buffers, bias correction, and decoupled weight decay.
   - Implements `clip_grad_norm_` (global L2 norm clipping), `cosine_warmup_lr`, and `wsd_lr`.
   - Runs a 50-step optimization test and verifies exact numerical behavior.

2. **`implementations/pytorch_optimizer_patterns.py`** (production PyTorch patterns):
   - Shows the **mandatory** `param_groups` split: 2D+ weight matrices get `weight_decay=0.1`, while 1D parameters (`bias`, `LayerNorm.weight`, `RMSNorm.weight`) get `weight_decay=0.0`.
   - Demonstrates `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` + `AdamW` + `LambdaLR` cosine schedule.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Applying weight decay to LayerNorm/RMSNorm gains and bias terms:** Shrinking normalization gains $\gamma$ toward 0 fights the network's ability to scale features, and shrinking biases hurts expressivity. Always filter `p.ndim >= 2` (or exclude `bias`/`norm`) into the decayed group and set `weight_decay=0.0` for 1D params.
2. **AdamW VRAM cost:** AdamW stores **2 extra FP32 state tensors** (`m` and `v`) per parameter. For a 7B parameter model, weights in BF16 take 14 GB, while AdamW states in FP32 take **56 GB**!
3. **Clipping gradients *after* `optimizer.step()` or per-layer instead of globally:** Always clip *before* `step()` and use the **global** norm across all parameters so the relative direction of the gradient vector is preserved.

### Practice Plan
```bash
python 04_deep_learning_and_model_making/03_optimizers_and_lr_schedules/implementations/adamw_and_schedules.py
python 04_deep_learning_and_model_making/03_optimizers_and_lr_schedules/exercises/verify_ex_01.py
```
In `exercises/ex_01_adamw_from_scratch.py`, you will implement `adamw_step` and `cosine_warmup_lr` from scratch and verify parameter equivalence over 50 steps (against both an exact analytical reference and `torch.optim.AdamW` if installed).
