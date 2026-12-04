# 17.03 — Uncertainty Quantification & Conformal Prediction Guarantees

## 1. What You Will Learn & Real ML Problem

Imagine you build a model that predicts how long a delivery will take, or whether a patient has pneumonia. Your model outputs a single number: **"28 minutes"** or **"Pneumonia probability: 0.72"**.

In production, single-number (**point**) predictions lie in two dangerous ways:
1. **Unknowable noise:** Traffic might randomly add anywhere from 2 to 25 minutes. Saying "28 minutes" hides the spread.
2. **Out-of-distribution ignorance:** If a patient comes in with a rare symptom pattern the model never saw during training, a neural network can still output `0.98` confidence—loudly wrong!

What we actually need in high-stakes ML (healthcare, autonomous driving, finance, SLA guarantees) is a **prediction interval** (e.g., `[19 min, 41 min]`) or **prediction set** (e.g., `{Viral Pneumonia, Bronchitis}`) that comes with a **mathematical coverage guarantee**:

> If you ask for **90% coverage** ($\alpha = 0.10$), the true answer is guaranteed to fall inside your predicted set **at least 90% of the time**—no matter what model you use (linear regression, XGBoost, or a 70B transformer) and **without assuming Gaussian errors**.

---

## 2. Watch It Break (Minimal Example)

A classic mistake engineers make is calibrating prediction intervals on the **same training data** the model already memorized. Watch what happens when we do that on a noisy problem:

```python
import random

random.seed(42)
# True relationship: y = 2*x + noise, where noise is in [-3, +3]
train = [(x, 2 * x + random.uniform(-3, 3)) for x in range(20)]
# An overfit lookup model memorizes the training points -> 0 residual on train!
memorized = {x: y for x, y in train}

train_residuals = [abs(y - memorized[x]) for x, y in train]
q_broken = sorted(train_residuals)[int(0.9 * len(train_residuals))]  # 0.0!

# Now test on unseen points (same distribution, fresh noise)
test = [(x, 2 * x + random.uniform(-3, 3)) for x in range(20)]
covered = sum(abs(y - 2 * x) <= q_broken for x, y in test)
print(f"Target coverage: 90% | Actual coverage: {covered / len(test):.0%}")
# Output: Target coverage: 90% | Actual coverage: 0%  <-- CATASTROPHIC!
```

**Why it broke:** Because the model was evaluated on data it already fit, its training residuals were artificially tiny (`0.0`). When fresh test data arrived, the interval width `+/- 0.0` missed **100%** of the test points.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Two Types of Uncertainty: Aleatoric vs. Epistemic

Before wrapping a model with Conformal Prediction, you should know the two flavors of uncertainty:

| Type | Plain English Meaning | Can More Data Fix It? | Example |
| :--- | :--- | :--- | :--- |
| **Aleatoric** (Data noise) | Irreducible randomness in the world | **No** | Predicting the exact outcome of a fair coin flip or noisy sensor |
| **Epistemic** (Model ignorance) | The model hasn't seen enough data in this region | **Yes** | Predicting house prices in a brand-new neighborhood |

**How Deep Ensembles measure both:**
Train $M$ independent models (say $M = 5$) with different random initializations and bootstrapped subsets of the training data. For a new input $x$:
- Each model $m$ predicts $\hat{y}_m(x)$.
- **Ensemble mean:** $\bar{y}(x) = \frac{1}{M} \sum_{m=1}^M \hat{y}_m(x)$
- **Epistemic uncertainty (disagreement):** $\sigma_{\text{epistemic}}(x) = \sqrt{\frac{1}{M} \sum_{m=1}^M (\hat{y}_m(x) - \bar{y}(x))^2}$

When $x$ is far from the training data, the $M$ models extrapolate differently and disagree—spiking $\sigma_{\text{epistemic}}$.

---

### B. Split Conformal Prediction (The Core Algorithm)

Split Conformal Prediction turns **any** trained model into a guaranteed interval/set predictor in 3 steps.

```
[ Full Dataset ]
       |
       +---> [ Train Split ] ------> Fit base model f_hat(x)
       |
       +---> [ Calibration Split (n points) ] ---> Compute error scores s_1 ... s_n
       |                                           Sort scores -> pick q_hat at (1 - alpha)
       |
       +---> [ Test Point x_new ] ---> Output [f_hat(x_new) - q_hat, f_hat(x_new) + q_hat]
```

Let's trace this with **tiny concrete numbers** for **90% coverage** ($\alpha = 0.10$):
1. Suppose we have $n = 9$ held-out calibration points (never seen during training).
2. We compute the **nonconformity score** $s_i = |y_i - \hat{f}(x_i)|$ for each calibration point. Suppose the sorted scores are:
   `[0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3, 3.1]`
3. **Finite-sample quantile formula:**
   We do **not** just take the 90th percentile! Because $n$ is finite, we apply the $(n+1)$ correction:
   $$k = \lceil (n + 1)(1 - \alpha) \rceil = \lceil (9 + 1)(0.90) \rceil = \lceil 9.0 \rceil = 9$$
   The 9th smallest score (1-indexed) is `3.1`. So $\hat{q} = 3.1$.
4. For any new test point $x_{\text{test}}$ where $\hat{f}(x_{\text{test}}) = 10.0$, our prediction interval is:
   $$[10.0 - 3.1,\; 10.0 + 3.1] = [6.9,\; 13.1]$$

**Why does this guarantee $P(Y_{\text{test}} \in C(X_{\text{test}})) \ge 1 - \alpha$?**
Because the calibration points and the test point are **exchangeable** (drawn i.i.d. from the same distribution, order doesn't matter). The test point's error $s_{\text{test}}$ is equally likely to rank 1st, 2nd, ..., or $(n+1)$-th among the $n+1$ scores! Thus, the chance it falls at or below rank $k = \lceil (n+1)(1-\alpha) \rceil$ is at least $\frac{k}{n+1} \ge 1 - \alpha$.

---

### C. Split Conformal for Classification (LAC & Adaptive Prediction Sets)

What if the model outputs class probabilities, e.g., for `{Cat, Dog, Fox}` it predicts `[0.55, 0.35, 0.10]`?

1. **LAC (Least Ambiguous Set):**
   - Nonconformity score on calibration point $(x_i, y_i)$: $s_i = 1 - \hat{p}(y_i \mid x_i)$.
   - Example: If true class is `Dog` ($\hat{p} = 0.35$), score is $1 - 0.35 = 0.65$.
   - Find quantile $\hat{q}$ across calibration scores.
   - At test time, include every class $y$ where $1 - \hat{p}(y \mid x_{\text{test}}) \le \hat{q}$ (i.e., $\hat{p}(y \mid x_{\text{test}}) \ge 1 - \hat{q}$).

2. **APS (Adaptive Prediction Sets):**
   - Sort predicted probabilities from highest to lowest: `[0.55 (Cat), 0.35 (Dog), 0.10 (Fox)]`.
   - Accumulate probability mass until you reach the true label $y_i$. If true label is `Dog`, cumulative mass is $0.55 + 0.35 = 0.90$. So $s_i = 0.90$.
   - Find quantile $\hat{q}$ of these cumulative masses.
   - At test time, add classes in descending probability order until the running sum exceeds $\hat{q}$.
   - **Why APS is better in practice:** Easy inputs (`[0.97, 0.02, 0.01]`) get a tight set of size 1 (`{Cat}`), while ambiguous inputs (`[0.40, 0.35, 0.25]`) automatically get a larger set (`{Cat, Dog, Fox}`).

---

## 4. Code Walkthrough

Open `implementations/conformal_and_ensemble.py` to see every piece in pure Python:

- `SimpleLinearRegressor` & `DeepEnsembleRegressor`:
  Trains $M$ linear models on bootstrapped samples of `(x, y)` using ordinary least squares. `predict_with_uncertainty(x)` returns `(mean_pred, epistemic_std)`. Notice how `epistemic_std` grows when `x` moves far outside the training range!
- `conformal_quantile(scores, alpha)`:
  Implements the exact finite-sample index `k = math.ceil((n + 1) * (1 - alpha))`. If `k > n` (e.g., asking for 99% coverage with only 20 calibration points), it safely returns `+inf` so the coverage guarantee is never violated.
- `SplitConformalRegressor`:
  - `calibrate(y_true, y_pred, alpha)` computes $|y_i - \hat{y}_i|$ and stores `q_hat`.
  - `predict_intervals(y_pred)` returns `(low, high)` tuples.
- `SplitConformalClassifier`:
  - `calibrate_aps(probs_list, y_true, alpha)` computes cumulative probability mass up to the true class.
  - `predict_sets_aps(probs_list)` sorts probabilities descending and includes classes until cumulative mass reaches `q_hat`.
- `main()` runs two experiments:
  1. Verifies empirical coverage >= 90% ($\alpha = 0.10$) on noisy regression and 4-class classification.
  2. Demonstrates the **training-set calibration bug** where coverage drops below target.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Calibrating on the training set:** Destroys exchangeability between calibration and test scores. Always use a **held-out calibration split** (typically 500–2,000 samples).
2. **Forgetting the $(n+1)$ finite-sample correction:** Using `np.quantile(scores, 1 - alpha)` instead of `ceil((n + 1) * (1 - alpha)) / n` under-covers when $n$ is small.
3. **Distribution Shift:** Conformal guarantees assume **exchangeability** (calibration and test come from the same distribution). If production data shifts (covariate shift), coverage can drop unless you use **Weighted Conformal Prediction** or re-calibrate on recent production labels.
4. **Coverage != Usefulness:** Returning `[-inf, +inf]` gives 100% coverage and 0% value. Always track **both** empirical coverage and **average interval width / set size**.

### Practice Plan
Run the reference implementation first:
```bash
python 17_frontier_ai_and_staff_architect/03_uncertainty_and_conformal_prediction/implementations/conformal_and_ensemble.py
```
Then complete the guided exercises in `exercises/ex_01_conformal_uq.py` and verify your work:
```bash
python 17_frontier_ai_and_staff_architect/03_uncertainty_and_conformal_prediction/exercises/verify_ex_01.py
```
