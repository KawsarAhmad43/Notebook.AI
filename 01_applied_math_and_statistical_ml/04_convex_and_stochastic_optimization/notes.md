# 01.04 — Optimization Dynamics, Lagrange Duals & Bayesian HPO (TPE)

## 1. What You Will Learn & Real ML Problem
Training models efficiently requires understanding two things:
1. **Parameter Optimization:** Why vanilla gradient descent oscillates in steep ravines and stalls on saddle points, while Momentum and Adam glide through them.
2. **Hyperparameter Optimization (HPO):** Why blind Grid Search over 8 hyperparameters burns 20x more GPU hours than **Tree-structured Parzen Estimators (TPE / Optuna)** paired with early stopping (**ASHA / MedianPruner**).

**Real ML Problem:** You have 4 hyperparameters (`lr`, `weight_decay`, `dropout`, `label_smoothing`) and a budget of 35 training runs. Grid search with 3 values per axis requires `3^4 = 81` full runs (and 8 axes would need `6,561` runs!). Meanwhile, your inner optimizer is stuck zig-zagging across a ravine with condition number `kappa = 500`.

---

## 2. Watch It Break (Minimal Example)
```python
# Ravine: f(x, y) = 0.05 * x^2 + 25.0 * y^2  (steep along y, flat along x)
x, y = 8.0, 0.5
lr = 0.045  # just above stability limit 2 / 50 = 0.04

for step in range(10):
    gx, gy = 0.1 * x, 50.0 * y
    x -= lr * gx
    y -= lr * gy
# y diverges: 0.5 -> -0.625 -> +0.781 -> ... -> +inf!
# If you lower lr to 0.01 to keep y stable, x barely moves toward 0!
```
**Why it broke:** A single global learning rate cannot simultaneously be small enough for the steep axis (`curvature = 50`) and large enough for the flat axis (`curvature = 0.1`).

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Saddle Points vs Local Minima in High Dimensions
In 1D, a zero-gradient point is usually a minimum or maximum. In `d = 1,000,000` dimensions, a critical point is only a local minimum if **all** `1,000,000` Hessian eigenvalues are positive (`~ (1/2)^d` probability!). Almost all zero-gradient points in deep learning are **saddle points** (positive curvature in some directions, negative in others).
- **Momentum** accumulates velocity `v = beta * v + grad`, canceling out high-frequency zig-zags in steep ravines while accelerating down flat valleys.
- **Adam** divides each parameter's update by its own running RMS gradient magnitude `sqrt(v_hat)`, giving flat directions a larger effective step size and steep directions a smaller one.

### B. Lagrangian Multipliers & KKT Intuition
Constrained optimization (`minimize f(x)` subject to `g_i(x) <= 0`) converts constraints into penalties:
```
L(x, lambda) = f(x) + sum_i lambda_i g_i(x),   with lambda_i >= 0
```
**KKT Complementary Slackness:** At the optimum `x*`, **`lambda_i * g_i(x*) = 0`** for every constraint:
- Either the constraint is **inactive** (`g_i(x*) < 0`), so the multiplier is zero (`lambda_i = 0`, constraint has no effect),
- Or the constraint is **active** (`g_i(x*) = 0`), and `lambda_i > 0` pushes back against `f(x)` (this is why only Support Vectors sitting on the margin have non-zero `alpha_i` in SVMs!).

### C. Grid vs Random vs TPE (Optuna) + MedianPruner
- **Grid Search:** Wastes budget testing identical values of unimportant hyperparameters (`3^4 = 81` runs only tests 3 distinct values of `lr`).
- **Random Search:** Tests `N` distinct values of every hyperparameter simultaneously.
- **TPE (Tree-structured Parzen Estimator):** Splits past trials into **good** `l(x)` (top `gamma = 25%`) and **bad** `g(x)` (bottom `75%`), fits Kernel Density Estimates to both, and picks the next candidate maximizing **`l(x) / g(x)`** (proportional to Expected Improvement).
- **MedianPruner / ASHA:** Checks intermediate validation loss at epochs 2 and 5. If a trial is worse than the median of previous trials at that epoch, kill it immediately and save the GPU hours!

```
  All past trials sorted by val_loss
  [ Top 25% -> fit KDE l(x) ]   [ Bottom 75% -> fit KDE g(x) ]
               \                        /
                +---> pick x maximizing l(x) / g(x)
```

---

## 4. Code Walkthrough (`implementations/optimization_and_tpe.py`)
1. `demo_ravine_optimizers()`: Runs 80 steps of Vanilla GD, Momentum (`beta=0.9`), and Adam on `0.05 x^2 + 25 y^2` (`kappa = 500`), showing Adam reaching near-zero loss while Vanilla GD stalls.
2. `demo_kkt_intuition()`: Verifies `lambda* * g(x*) = 0` on both an active (`x <= 2`) and inactive (`x <= 6`) constraint for `f(x) = (x - 4)^2`.
3. `tpe_suggest()` & `should_prune_median()`: Pure-Python 1D KDE per hyperparameter dimension maximizing `prod_d l_d(x_d) / g_d(x_d)` paired with early stopping at epochs 2 and 5.
4. `demo_tpe_vs_random()`: Benchmarks 35 trials of Random Search (`350` epochs) vs TPE + MedianPruner, achieving lower validation loss in roughly half the total epochs.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan
- **Interview Trap:** "Should I run Grid Search over 8 hyperparameters?" **Never.** Use Random Search or TPE (Optuna) with log-uniform priors for learning rates/weight decay, plus ASHA/MedianPruner.
- **Pruning Trap:** Don't prune at epoch 1 on models with learning-rate warmup or cosine schedules where slow-start configs look bad early but win at the end—set a warmup grace period (`n_warmup_steps`).
- **Large-Scale LLM Reality:** Full HPO is too expensive for 70B models; frontier labs use **muP (Maximal Update Parametrization)** to transfer optimal hyperparameters from a 100M proxy model to 70B.

**Run & Verify:**
```bash
python 01_applied_math_and_statistical_ml/04_convex_and_stochastic_optimization/implementations/optimization_and_tpe.py
python 01_applied_math_and_statistical_ml/04_convex_and_stochastic_optimization/exercises/verify_ex_01.py
```
