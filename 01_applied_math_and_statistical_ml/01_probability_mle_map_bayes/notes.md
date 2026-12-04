# 01.01 — Distributions, MLE vs MAP & Bayesian Updating

## 1. What You Will Learn & Real ML Problem
In ML, loss functions and regularizers are not arbitrary formulas someone guessed in the 1990s:
- **MSE loss** is Maximum Likelihood Estimation (MLE) under Gaussian noise.
- **Cross-Entropy loss** is MLE under a Categorical/Bernoulli likelihood.
- **L2 weight decay** is Maximum A Posteriori (MAP) estimation under a Gaussian prior on weights.
- **L1 regularization** is MAP estimation under a Laplace prior on weights.

**Real ML Problem:** Imagine you are predicting click-through rates for a new ad, or fitting a linear model with 5 features on only 20 samples where two features are strongly correlated (`x2 ≈ x0`). If you use pure MLE:
1. On 3 observed ad clicks out of 3 impressions, MLE predicts `P(click) = 1.0` and `P(no_click) = 0.0`. The very first non-click causes `-log(0.0) = +inf` loss!
2. On correlated features, MLE blows up opposing weights (e.g., `w0 = +18.4, w2 = -15.3`) to chase random label noise, destroying generalization.

---

## 2. Watch It Break (Minimal Example)
Run this 10-line mental check (or try it in Python):

```python
import math

# Suppose we saw 3 heads in 3 coin flips. MLE says p = 3/3 = 1.0.
p_mle = 3 / 3

# Now a 4th flip comes up Tails (y = 0). Compute Negative Log-Likelihood:
y = 0
nll = -(y * math.log(p_mle) + (1 - y) * math.log(1.0 - p_mle))
# -> ValueError: math domain error (because log(0.0) is -infinity!)
```

**Why it broke:** MLE trusts the tiny sample 100% and assigns zero probability to unseen events. Adding a prior (MAP) or tracking the full posterior (Bayesian updating) prevents zero-probability collapse and tames exploding weights.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Five Distributions Every ML Engineer Uses Daily
1. **Bernoulli(`p`):** Single binary outcome `y in {0, 1}` (click/no-click, binary classification). `P(y|p) = p^y (1-p)^(1-y)`.
2. **Categorical(`p_1, ..., p_K`):** One-of-K outcome (next-token prediction over vocabulary `K = 128,000`). Logits pass through Softmax to produce `p`.
3. **Gaussian `N(mu, sigma^2)`:** Continuous targets (regression residuals) and smooth weight priors. Tails decay exponentially fast (`exp(-z^2 / 2)`), so outliers are heavily penalized.
4. **Dirichlet(`alpha_1, ..., alpha_K`):** A distribution *over* probability vectors `p` (conjugate prior for Categorical). Used in topic models (LDA) and Bayesian uncertainty over class probabilities.
5. **Log-Normal:** If `log(X) ~ N(mu, sigma^2)`, then `X` is Log-Normal. Models strictly positive, heavy-tailed quantities in ML systems: inference latencies, token frequencies, and gradient norms.

### B. MLE: Deriving MSE and Cross-Entropy
MLE chooses parameters `theta` that maximize the probability of the observed data `D = {x_1, ..., x_n}`:
```
theta_MLE = argmax_theta  sum_{i=1}^n log p(x_i | theta)
          = argmin_theta -sum_{i=1}^n log p(x_i | theta)   <-- Negative Log-Likelihood (NLL)
```
Plug in a Gaussian likelihood `p(y_i | x_i, w) = N(y_i; w^T x_i, sigma^2)`:
```
-log p(y_i | x_i, w) = 0.5 * log(2 * pi * sigma^2) + (y_i - w^T x_i)^2 / (2 * sigma^2)
```
The first term does not depend on `w`. Dropping constants leaves **`(y_i - w^T x_i)^2`** — **Mean Squared Error (MSE)**!

### C. MAP: Why Priors Become Regularization
Instead of maximizing `p(D | w)`, MAP maximizes the **posterior** `p(w | D) ∝ p(D | w) * p(w)`:
```
w_MAP = argmin_w [ -sum_{i=1}^n log p(y_i | x_i, w) - log p(w) ]
```
- **Gaussian Prior** `w_j ~ N(0, tau^2)`:
  `-log p(w_j) = w_j^2 / (2 * tau^2) + const` -> adds **`lambda * ||w||_2^2`** (**L2 / Ridge**). Shrinks all weights smoothly toward 0.
- **Laplace Prior** `w_j ~ Laplace(0, b)`:
  `-log p(w_j) = |w_j| / b + const` -> adds **`lambda * ||w||_1`** (**L1 / Lasso**). The sharp peak at `0` snaps weak features to **exact zero** (sparsity).

```
   MLE (no prior)          MAP Gaussian (L2)         MAP Laplace (L1)
   w0 = +18.4              w0 = +1.52                w0 = +2.85
   w2 = -15.3              w2 = +1.41                w2 =  0.000  <-- exact zero!
   (explodes on noise)     (shares weight)           (selects sparse features)
```

### D. Bayesian Updating & Variance Propagation
MAP still gives a single point estimate (the mode). **Full Bayesian updating** keeps the entire distribution over parameters:
- **Coin / Beta-Binomial:** Prior `Beta(alpha, beta)` + `k` heads in `n` flips -> Posterior `Beta(alpha + k, beta + n - k)`. With `Beta(2, 2)` and `3` heads in `3` flips, posterior is `Beta(5, 2)` with mean `5/7 = 0.714` and non-zero uncertainty.
- **Bayesian Linear Regression:** Posterior covariance `S_N = (tau^{-2} I + sigma^{-2} X^T X)^{-1}`. For a new input `x*`, predictive variance is:
  ```
  Var(y* | x*, D) = sigma_noise^2  +  x*^T S_N x*
                    (aleatoric)      (epistemic: grows large far from training data!)
  ```

---

## 4. Code Walkthrough (`implementations/mle_map_bayes.py`)
1. `demo_coin_updating()`: Compares `p_mle = 1.0` against `Beta(2, 2)` MAP (`0.8000`) and full Bayesian mean (`0.7143 +/- 0.1597`).
2. `fit_ols_mle()` & `fit_ridge_map()`: Builds `X^T X` (`[5, 5]`) and `X^T y` (`[5]`). Ridge simply adds `l2_lambda` to the diagonal of `X^T X` before Gaussian elimination.
3. `fit_lasso_map()`: Uses coordinate descent with `soft_threshold(rho_j, l1_lambda)` to minimize `0.5 ||y - Xw||^2 + l1_lambda ||w||_1`. Notice how irrelevant weights snap to `0.000`.
4. `demo_bayesian_uncertainty()`: Computes `S_post` and evaluates `sigma_noise^2 + x^T S_post x` on an in-distribution point vs an out-of-distribution point (`x_ood = [5, -5, 5, 4, -4]`), showing predictive std jumping sharply on OOD inputs.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan
- **Interview Trap (Likelihood vs Posterior):** Confusing `P(X | theta)` with `P(theta | X)`. Example: a rare disease (`1%` base rate) and a `95%` accurate test—if you ignore the prior `P(theta)`, you overestimate the posterior probability of disease by ~5x.
- **Adam vs AdamW:** In standard SGD, L2 regularization equals weight decay. In Adam, L2 gets divided by adaptive gradient scales, breaking the Gaussian MAP equivalence—which is why modern LLMs use **decoupled weight decay (AdamW)**.
- **When to use Bayesian Uncertainty:** Active learning, Bayesian optimization, Thompson sampling in bandits, and OOD safety checks. Avoid full Bayesian posteriors in ultra-low-latency serving where a single forward pass is required.

**Run & Verify:**
```bash
python 01_applied_math_and_statistical_ml/01_probability_mle_map_bayes/implementations/mle_map_bayes.py
python 01_applied_math_and_statistical_ml/01_probability_mle_map_bayes/exercises/verify_ex_01.py
```
