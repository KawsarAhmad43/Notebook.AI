# 03.10 — CV Strategies, Metrics, Calibration, A/B Testing & Bandits

## 1. What You Will Learn & Real ML Problem

Imagine your fraud model scores **99.5% ROC-AUC** offline. You ship it to production and three things go wrong immediately:
1. It flags 10x more false positives than expected (only 0.1% of real transactions are fraud, so ROC-AUC hid the false positive flood).
2. When the model predicts `0.80` probability, the actual fraud rate is `0.25` — downstream pricing/blocking rules break because probabilities are **uncalibrated**.
3. Your PM checks the online A/B test $p$-value every morning for 20 days and ships the model as soon as $p < 0.05$ — a textbook **peeking trap** that ships a zero-lift model.

This lesson covers the full evaluation, calibration, and online experimentation toolkit required at top tech and AI companies.

---

## 2. Watch It Break (Minimal Example)

1. **Quoting ROC-AUC on 0.1% positive fraud data:**
```python
# 10 fraud cases, 9,990 normal cases
# A model ranks all 10 fraud cases in the top 200 predictions (190 false alarms!).
# False Positive Rate = 190 / 9990 = 1.9%  --> ROC-AUC looks like ~0.99!
# Precision = 10 / 200 = 5.0%             --> PR-AUC exposes the disaster!
```

2. **Peeking at an A/B test daily:**
If you check a $p < 0.05$ test once at the end of 20 days, your false-positive rate is **5%**. If you peek every day for 20 days and stop whenever $p < 0.05$, your true false-positive rate inflates to **~25%+**.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Cross-Validation Strategies (Stopping Data Leakage)
- **`StratifiedKFold`:** Keeps the exact same class ratio (e.g., 2% positive) in every fold. Use for standard tabular IID data.
- **`GroupKFold`:** Keeps all rows sharing the same `user_id`, `patient_id`, or `session_id` in the **same** fold. Without this, the model memorizes user IDs instead of generalizing.
- **`PurgedTimeSeriesSplit`:** Always trains on the past and validates on the future, plus leaves an **embargo gap** between train-end and val-start so overlapping time-window features (like 7-day rolling averages) do not leak future labels into training.

```
Purged TimeSeriesSplit:
Fold 1: [Train Train Train] [embargo] [Val]
Fold 2: [Train Train Train Train Train] [embargo] [Val]
```

---

### B. Probability Calibration & ECE
A model is **calibrated** if among all predictions with $\hat{p} \approx 0.70$, roughly **70%** are actually `y = 1`.
- **Expected Calibration Error (ECE):** Split predictions into $M$ probability bins $B_m$ (e.g., `[0.0–0.1), [0.1–0.2), ...`):
  $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
- **Platt Scaling:** Fits two scalars $(a, b)$ on a held-out calibration set using log-loss:
  $$P(y=1 \mid z) = \sigma(a z + b)$$
  If a model is overconfident (e.g., GBDT or SVM), $a < 1$ softens extreme probabilities toward `0.5`.
- **Isotonic Regression:** Non-parametric step function that enforces monotonic probabilities; needs more data ($>1,000$ samples) than Platt Scaling to avoid overfitting.

---

### C. Online A/B Testing & CUPED Variance Reduction
In an A/B test, **Statistical Power** (typically 80%) is the probability of detecting a true lift $\Delta$ if it exists. Smaller variance $\sigma^2$ means you need fewer users or fewer days.

**CUPED (Controlled-experiment Using Pre-Experiment Data):**
Suppose you measure user spend $Y$ during the experiment, and you also know each user's pre-experiment spend $X$ (before treatment started, so $X$ is independent of treatment!).
$$Y_{\text{cuped}} = Y - \theta (X - \bar{X}), \qquad \theta = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}$$
Because subtracting a pre-experiment covariate does not change the expected treatment lift, $\mathbb{E}[\bar{Y}_{\text{trt}} - \bar{Y}_{\text{ctrl}}]$ stays unbiased, while variance drops by a factor of **$(1 - \rho^2)$**! If pre-experiment and in-experiment spend correlate at $\rho = 0.8$, variance drops by **64%** (nearly $3\times$ faster A/B tests).

---

### D. Multi-Armed Bandits (UCB1 vs Thompson Sampling)
Standard A/B tests split traffic 50/50 until the end, wasting half your traffic on a losing variant. **Bandits** balance **Exploration** (testing uncertain arms) and **Exploitation** (sending traffic to the current winner).
- **UCB1 (Deterministic Optimism):**
  $$\text{Score}_a = \hat{\mu}_a + c \sqrt{\frac{\ln t}{N_a}}$$
  Arms with few pulls $N_a$ get a wide uncertainty bonus; as $N_a$ grows, the bonus shrinks.
- **Thompson Sampling (Bayesian Posterior Sampling):**
  For Bernoulli rewards (click / no-click), model each arm's conversion rate as $\text{Beta}(\alpha_a, \beta_a)$ starting at $\text{Beta}(1, 1)$. Each round, sample $\theta_a \sim \text{Beta}(\alpha_a, \beta_a)$, pull the arm with the highest sample, and update $\alpha_a \mathrel{+}= 1$ on reward `1` or $\beta_a \mathrel{+}= 1$ on reward `0`.

---

## 4. Code Walkthrough

### `implementations/experimentation_scratch.py` (Zero-Dependency Pure Python)
1. **CV Splitters** (lines 29–73): `stratified_kfold`, `group_kfold` (greedy balanced assignment of groups), and `purged_timeseries_split` (expanding window + `embargo` gap).
2. **`roc_auc_score` & `pr_auc_score`** (lines 79–104): Exact pairwise ranking for ROC-AUC and step-wise Average Precision for PR-AUC.
3. **`expected_calibration_error` & `PlattScaler`** (lines 110–148): Bins probabilities into `n_bins` for ECE and optimizes $(a, b)$ with gradient descent on binary cross-entropy.
4. **`cuped_ab_test`** (lines 154–188): Computes pooled $\theta = \text{Cov}(Y,X)/\text{Var}(X)$, adjusts both control and treatment outcomes, and reports raw vs CUPED standard error, z-stat, and `% variance reduction`.
5. **`UCB1Bandit` & `ThompsonSamplingBandit`** (lines 194–236): Implements both bandits and runs a 10,000-round cumulative regret comparison.

### `implementations/production_experimentation.py`
Shows `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit(gap=5)`, `CalibratedClassifierCV(method="sigmoid")`, `average_precision_score`, and Welch's t-test via `scipy.stats.ttest_ind`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Calibrating on the training set:** Fitting Platt Scaling or Isotonic Regression on the same training data used to fit the base model learns nothing (the base model is already overconfident on its training data). Always calibrate on a **held-out split or via cross-validation** (`CalibratedClassifierCV`).
2. **Using `GroupKFold` vs `StratifiedKFold`:** If one user has 50 rows, `StratifiedKFold` puts 40 rows in train and 10 in val — leaking user behavior. Always group by `user_id` first.
3. **Confusing Bandits with A/B tests:** Bandits minimize **regret** (maximizing reward during the test), which means traffic shifts unevenly and makes unbiased causal inference harder. Use fixed-horizon A/B tests (+ CUPED) when you need clean, long-term causal measurement; use bandits for short-lived headlines, ads, or recommendations.

### Practice Plan
```bash
python implementations/experimentation_scratch.py
python exercises/ex_01_experimentation.py
python exercises/verify_ex_01.py
```
