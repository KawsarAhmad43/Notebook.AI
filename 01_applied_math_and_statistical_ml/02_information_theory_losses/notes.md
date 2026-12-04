# 01.02 — Entropy, Cross-Entropy, KL/JSD & Mutual Information

## 1. What You Will Learn & Real ML Problem
Every classifier, VAE, GAN, knowledge distillation pipeline, and RLHF alignment loop is optimizing an information-theoretic divergence.

**Real ML Problem:** Suppose you distill a 70B teacher LLM `P` into a small 1B student `Q`, or train an RLHF policy `pi_theta` regularized toward a base model `pi_ref`.
- If you pick **Forward KL** (`KL(P || Q)`), the student stretches its probability mass to cover every possible answer the teacher might give, often putting probability mass in the empty valley between two valid answers (blurry/hedged outputs).
- If you pick **Reverse KL** (`KL(Q || P)`), the student locks onto one safe mode and ignores the rest (mode collapse / repetitive answers).

Picking the wrong direction of `KL` silently breaks generative quality.

---

## 2. Watch It Break (Minimal Example)
```python
import math

P = [0.5, 0.5]   # true data has two equally likely modes
Q = [1.0, 0.0]   # model puts zero probability on mode 2

# Forward KL(P || Q) = sum P(x) * log(P(x) / Q(x))
kl_fwd = 0.5 * math.log(0.5 / 1.0) + 0.5 * math.log(0.5 / 0.0)
# -> ZeroDivisionError! (infinite penalty when Q misses a mode where P > 0)
```
**Why it broke:** Because `P(x) > 0` where `Q(x) = 0`, `P(x) / Q(x) = +inf`. Forward KL *forbids* `Q` from assigning zero probability anywhere `P` has mass.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Shannon Entropy `H(P)` & Cross-Entropy `H(P, Q)`
- **Entropy** `H(P) = -sum_x P(x) log P(x)` measures the irreducible uncertainty of `P` (minimum average message length in nats or bits). A deterministic coin `[1.0, 0.0]` has `H = 0`; a fair coin `[0.5, 0.5]` has `H = ln(2) = 0.693 nats` (`1 bit`).
- **Cross-Entropy** `H(P, Q) = -sum_x P(x) log Q(x)` is the expected message length if reality follows `P` but you encode using model `Q`.
- **The Fundamental Identity:**
  ```
  H(P, Q) = H(P) + KL(P || Q)
  ```
  Since `H(P)` is constant with respect to model parameters `theta`, **minimizing Cross-Entropy loss in classification is mathematically identical to minimizing `KL(P || Q)`**.

### B. Forward KL vs Reverse KL (The Core Geometry)
Suppose `P` is a bimodal distribution with peaks at `-3` and `+3`, and `Q = N(mu, sigma^2)` is a single Gaussian.

```
Target P (bimodal):     /\                  /\
                       /  \                /  \
                 _____/    \______________/    \_____
                     -3        0         +3

Forward KL(P || Q):     ____________________________
(mean-seeking /        /                            \
 mode-covering)   ____/       mu = 0, sigma ~ 3.1    \____   <-- covers both peaks,
                                                                 puts mass in dead valley!

Reverse KL(Q || P):                        /\
(mode-seeking /                           /  \
 zero-forcing)    _______________________/    \_____         <-- locks onto +3 peak,
                                        mu=+3, sigma~0.7         ignores -3 completely!
```

1. **Forward KL** `KL(P || Q) = sum P(x) log(P(x) / Q(x))`:
   - Sampled under `P`. Wherever `P(x) > 0`, `Q(x)` *must* be `> 0` to avoid `+inf`.
   - Result: `Q` covers all modes (`mu = 0, sigma = 3.08`), explaining why VAEs and MLE-trained models can look blurry.
2. **Reverse KL** `KL(Q || P) = sum Q(x) log(Q(x) / P(x))`:
   - Sampled under `Q`. Wherever `P(x) ~ 0`, `Q(x)` *must* be `~ 0` to avoid `+inf`.
   - Result: `Q` forces itself to zero in the valley and collapses onto a single mode (`mu = +3.0, sigma = 0.70`). This is used in RLHF (`KL(pi_theta || pi_ref)`) so the policy never wanders into gibberish tokens where `pi_ref ~ 0`.

### C. Jensen-Shannon Divergence (JSD) & Mutual Information (MI)
- **JSD:** `JSD(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)` where `M = 0.5 * (P + Q)`. It is **symmetric** (`JSD(P||Q) = JSD(Q||P)`) and bounded in `[0, ln 2]`.
- **Mutual Information:** `I(X; Y) = KL(P(X, Y) || P(X) P(Y))`. Measures how much knowing `X` reduces uncertainty about `Y`. If `X` and `Y` are independent, `P(X,Y) = P(X)P(Y)` so `I(X; Y) = 0`. In contrastive learning (CLIP, SimCLR), the **InfoNCE** loss is a tractable lower bound on `I(X; Y)`.

---

## 4. Code Walkthrough (`implementations/kl_forward_vs_reverse.py`)
1. `entropy()`, `cross_entropy()`, `kl_divergence()`, `js_divergence()`: Pure Python implementations with `EPS = 1e-12` guarding `log(0)`.
2. `mutual_information(joint)`: Computes marginal distributions `px`, `py` from a 2D joint table and sums `P(x,y) log(P(x,y) / (P(x)P(y)))`.
3. `fit_gaussian_kl()`: Evaluates a bimodal mixture `P` on a 201-point grid `[-7, 7]` and optimizes `(mu, log_sigma)` of `Q` using central finite differences.
4. `ascii_density_plot()`: Prints side-by-side density bars showing `Q_fwd` spanning the middle valley while `Q_rev` hugs the right peak.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan
- **Interview Trap:** "Is `KL(P || Q)` a distance metric?" **No!** It is asymmetric (`KL(P||Q) != KL(Q||P)`) and violates the triangle inequality. Use `JSD` or Wasserstein distance when symmetry is required.
- **RLHF Trap:** In PPO/GRPO for LLMs, the penalty is `beta * KL(pi_theta || pi_ref)` (Reverse KL), evaluated on samples generated by `pi_theta`. Using Forward KL would require sampling from `pi_ref` and would prevent the model from sharpening onto high-reward responses.

**Run & Verify:**
```bash
python 01_applied_math_and_statistical_ml/02_information_theory_losses/implementations/kl_forward_vs_reverse.py
python 01_applied_math_and_statistical_ml/02_information_theory_losses/exercises/verify_ex_01.py
```
