# 03.01 — Linear, Polynomial, Ridge, Lasso & ElasticNet Regression (From Scratch)

## 1. What You Will Learn & Real ML Problem
Suppose you are building a house-price predictor for a real estate platform. You have features like `square_feet` (ranging from `500` to `5,000`), `num_bedrooms` (`1` to `6`), and 20 noisy neighborhood metrics that might not actually affect price.

Two things go wrong in real ML projects when you fit a plain line:
1. **Unscaled features break regularization:** If you penalize weight size, `square_feet` has a tiny weight (say `0.15`) while `num_bedrooms` has a huge weight (`25000`), so the penalty crushes `num_bedrooms` and ignores `square_feet`.
2. **Too many polynomial features cause wild overfitting:** Bending a curve through every training point gives near-zero training error and terrible predictions on new houses.

In this topic, you will build five models from scratch in pure Python:
- **OLS (Normal Equation & Gradient Descent)**
- **Polynomial Regression**
- **Ridge Regression (L2)**
- **Lasso Regression (L1 via Coordinate Descent)**
- **ElasticNet (L1 + L2)**

---

## 2. Watch It Break (Minimal Example)
Look at what happens when you fit a high-degree polynomial without regularization on 8 noisy points:

```python
# 8 training points on y = x^2 + noise, fit with degree-7 polynomial
xs = [[-1.0 + 2.0 * i / 7.0] for i in range(8)]
ys = [x[0]**2 + (0.1 if i % 2 == 0 else -0.1) for i, x in enumerate(xs)]

# Degree 7 has 7 weights + 1 bias = 8 parameters for 8 points!
# Result: train MSE = 0.0000, but between points the curve swings wildly to +/- 15.0!
```

**Why it broke:** When the number of parameters approaches the number of training rows (`N = 8`), the solver bends the curve to memorize the `+/- 0.1` noise instead of the underlying `x^2` parabola. The weights explode to huge positive and negative numbers that cancel out on training points and blow up everywhere else.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Linear Regression: `y_hat = Xw + b`
Given `N` examples and `d` features:
- `X` has shape `(N, d)` (each row is one house).
- `w` has shape `(d,)` (one weight per feature).
- `b` is a single number (the baseline price when all features are 0).

For a single example `x = [1200, 3]` with `w = [0.1, 20.0]` and `b = 50.0`:
`y_hat = 1200 * 0.1 + 3 * 20.0 + 50.0 = 120 + 60 + 50 = 230`.

We measure error with **Mean Squared Error (MSE)**:
`L = (1 / 2N) * sum((y_hat_i - y_i)^2)`
*(The `1/2` is only there so the `2` from the derivative cancels out cleanly.)*

#### Two Ways to Find `w` and `b`:
1. **Normal Equation (Exact Shot):**
   Prepend a column of `1`s to `X` so `theta = [b, w_1, ..., w_d]`. Setting the gradient to zero gives:
   `theta = (X^T X)^(-1) X^T y`
   - **Pros:** Exact answer in one shot, no learning rate needed.
   - **Cons:** Inverting a `(d+1) x (d+1)` matrix costs `O(d^3)` time. If `d = 20,000`, your RAM and CPU choke.
2. **Gradient Descent (Iterative Steps):**
   Start at `w = 0, b = 0`. Repeatedly step downhill:
   ```
   error  = (X @ w + b) - y          # shape (N,)
   grad_b = mean(error)              # scalar
   grad_w = (1 / N) * X^T @ error    # shape (d,)
   w = w - lr * grad_w
   b = b - lr * grad_b
   ```
   - **Pros:** Scales to millions of rows and thousands of features.
   - **Cons:** Needs feature scaling (`StandardScaler`) and a good learning rate `lr`.

---

### B. Feature Scaling (`StandardScaler`)
Before Gradient Descent or Regularization, transform every column `j` using **training** mean and standard deviation:
`x_scaled = (x - mean_train) / std_train`

```
Unscaled loss bowl (stretched oval)       Scaled loss bowl (round circle)
  w2                                        w2
  |   (=========*=========)                 |       (  *  )
  |  GD zig-zags slowly                     |     GD walks straight to *
  +----------------------- w1               +----------------------- w1
```

---

### C. Polynomial Features & Bias-Variance Trade-off
To fit curves with a linear model, create new columns like `[x, x^2, x^3, ...]`. The model is still linear in the weights (`w1*x + w2*x^2`), so the exact same solvers work!
- **Underfitting (High Bias):** Degree 1 on a curved dataset misses the shape on both train and test.
- **Just Right:** Degree 2 matches the curve on both train and test.
- **Overfitting (High Variance):** Degree 9 memorizes noise; train error is ~0, test error explodes.

---

### D. Ridge (L2), Lasso (L1), and ElasticNet
All three add a penalty to the loss so weights stay small:

| Model | Penalty Added to `(1/2N)||Xw+b-y||^2` | Effect on Weights |
| :--- | :--- | :--- |
| **Ridge (L2)** | `+ (alpha / 2) * sum(w_j^2)` | Shrinks all weights proportionally toward 0 (never exact 0). |
| **Lasso (L1)** | `+ alpha * sum(|w_j|)` | Forces useless feature weights to **exact 0.0** (feature selection). |
| **ElasticNet** | `+ alpha * (rho * ||w||_1 + 0.5*(1-rho) * ||w||_2^2)` | Combines sparsity (L1) + stability when features are correlated (L2). |

#### Why Does Lasso Produce Exact Zeros? (Coordinate Descent & Soft-Thresholding)
Because `|w_j|` has a sharp V-corner at `0`, we cannot use standard smooth derivatives at `0`. Instead, **Coordinate Descent** updates one weight `w_j` at a time while holding all other weights fixed:
1. Compute the correlation between feature `j` and the residual error (excluding feature `j`):
   `rho_j = (1 / N) * sum_i X[i][j] * (y[i] - pred_without_j[i])`
2. Apply **soft-thresholding**:
   - If `rho_j > alpha`: `w_j = (rho_j - alpha) / col_sq_j`
   - If `rho_j < -alpha`: `w_j = (rho_j + alpha) / col_sq_j`
   - If `|rho_j| <= alpha`: **`w_j = 0.0`** (snapped to exact zero!)

Concrete example: Suppose `alpha = 0.4`. If a noisy feature only has `rho_j = 0.25`, it falls inside `[-0.4, +0.4]`, so Lasso sets `w_j = 0.0` immediately.

---

## 4. Code Walkthrough (`implementations/`)
1. [`implementations/regression_scratch.py`](implementations/regression_scratch.py):
   - `StandardScaler` computes column means and population standard deviations (`fit` on train, `transform` on train/test).
   - `PolynomialFeatures` recursively generates all monomial terms up to `degree`.
   - `_solve_linear_system` implements Gaussian elimination with partial pivoting (swapping the largest pivot row to avoid dividing by tiny numbers).
   - `OLSNormalEquation` prepends a `1.0` column for the unpenalized bias and solves `(X^T X) theta = X^T y`.
   - `RidgeRegression` reuses `OLSNormalEquation` with `ridge_eps = N * alpha` added to the diagonal of `X^T X` (skipping index `0` so bias is never penalized).
   - `LassoCoordinateDescent` and `ElasticNetCoordinateDescent` loop over coordinates `j`, compute partial residuals `rho_j`, and apply `_soft_threshold`.
2. [`implementations/production_regression.py`](implementations/production_regression.py):
   - Wraps `StandardScaler`, `PolynomialFeatures`, `RidgeCV`, `LassoCV`, and `ElasticNet` inside `sklearn.pipeline.make_pipeline` so scaling statistics never leak from test data.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Use Cases
- **Pricing, Demand & Risk Scoring:** Interpretable coefficients tell stakeholders *why* a prediction changed.
- **Linear Probes on Deep Embeddings:** Training Ridge/Logistic regression on frozen LLM or vision embeddings is a fast baseline and diagnostic tool.

### Interview Traps
1. **"Why did you scale features before Ridge/Lasso?"** Without `StandardScaler`, features with large units (e.g., income in dollars vs age in years) have smaller weights and escape the penalty.
2. **"Should you regularize the bias term `b`?"** Never! Penalizing `b` shifts all predictions toward zero instead of simplifying the slope.
3. **"Lasso vs Ridge when two features are identical?"** Lasso arbitrarily picks one and zeros the other; Ridge splits the weight evenly (`w/2, w/2`). ElasticNet gives both stability and sparsity.

### Practice Plan
Run the from-scratch implementations and verify your exercise:
```bash
python 03_classical_ml_and_experimentation/01_linear_and_polynomial_regression/implementations/regression_scratch.py
python 03_classical_ml_and_experimentation/01_linear_and_polynomial_regression/exercises/verify_ex_01.py
```
