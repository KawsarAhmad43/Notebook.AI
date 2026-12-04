"""
01.01 — Distributions, MLE vs MAP & Bayesian Updating (Pure Python)

Demonstrates:
1. Beta-Binomial coin updating: MLE vs MAP vs full Bayesian posterior & credible interval.
2. Linear regression: MLE (OLS) vs Gaussian MAP (Ridge / L2) vs Laplace MAP (Lasso / L1)
   on collinear, noisy features to show coefficient shrinkage and sparsity.
3. Bayesian linear regression posterior covariance & predictive variance on
   in-distribution vs out-of-distribution inputs.
"""

import math
import random


# ---------------------------------------------------------------------------
# 1. Small pure-Python linear algebra helpers
# ---------------------------------------------------------------------------

def mat_transpose(A: list[list[float]]) -> list[list[float]]:
    rows, cols = len(A), len(A[0])
    return [[A[r][c] for r in range(rows)] for c in range(cols)]


def mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    rows_a, cols_a = len(A), len(A[0])
    cols_b = len(B[0])
    out = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        for k in range(cols_a):
            a_ik = A[i][k]
            for j in range(cols_b):
                out[i][j] += a_ik * B[k][j]
    return out


def mat_vec_mul(A: list[list[float]], x: list[float]) -> list[float]:
    return [sum(row[j] * x[j] for j in range(len(x))) for row in A]


def solve_linear_system(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve A x = b using Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot_row] = M[pivot_row], M[col]
        pivot = M[col][col]
        if abs(pivot) < 1e-12:
            raise ValueError("Matrix is singular or nearly singular (MLE failed!).")

        for r in range(col + 1, n):
            factor = M[r][col] / pivot
            for c in range(col, n + 1):
                M[r][c] -= factor * M[col][c]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        rhs = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = rhs / M[i][i]
    return x


def invert_matrix(A: list[list[float]]) -> list[list[float]]:
    n = len(A)
    cols = []
    for j in range(n):
        e_j = [1.0 if i == j else 0.0 for i in range(n)]
        cols.append(solve_linear_system(A, e_j))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


# ---------------------------------------------------------------------------
# 2. Part A: Coin Flipping — MLE vs MAP vs Bayesian Posterior
# ---------------------------------------------------------------------------

def demo_coin_updating() -> None:
    print("=" * 65)
    print("PART A: Coin Flipping (3 Heads out of 3 Flips)")
    print("=" * 65)
    heads, tails = 3, 0
    n = heads + tails

    # MLE: p_MLE = k / n
    p_mle = heads / n
    print(f"MLE estimate:            p = {p_mle:.4f}  (predicts P(tails) = 0.0000!)")

    # MAP with Beta(alpha=2, beta=2) prior: mode = (alpha + k - 1) / (alpha + beta + n - 2)
    alpha0, beta0 = 2.0, 2.0
    p_map = (alpha0 + heads - 1.0) / (alpha0 + beta0 + n - 2.0)

    # Full Bayesian posterior: Beta(alpha0 + heads, beta0 + tails)
    alpha_post = alpha0 + heads
    beta_post = beta0 + tails
    p_bayes_mean = alpha_post / (alpha_post + beta_post)
    post_var = (alpha_post * beta_post) / (
        ((alpha_post + beta_post) ** 2) * (alpha_post + beta_post + 1.0)
    )
    post_std = math.sqrt(post_var)

    print(f"MAP (Beta(2,2) prior):   p = {p_map:.4f}")
    print(f"Bayesian Posterior Mean: p = {p_bayes_mean:.4f} +/- {post_std:.4f} (std)")
    print(f"Posterior distribution:  Beta({alpha_post:.1f}, {beta_post:.1f})\n")


# ---------------------------------------------------------------------------
# 3. Part B: Regression — MLE vs Gaussian MAP (L2) vs Laplace MAP (L1)
# ---------------------------------------------------------------------------

def fit_ols_mle(X: list[list[float]], y: list[float]) -> list[float]:
    Xt = mat_transpose(X)
    XtX = mat_mul(Xt, X)
    Xty = mat_vec_mul(Xt, y)
    return solve_linear_system(XtX, Xty)


def fit_ridge_map(X: list[list[float]], y: list[float], l2_lambda: float) -> list[float]:
    """Gaussian prior N(0, tau^2) => minimize ||y - Xw||^2 + l2_lambda ||w||_2^2."""
    Xt = mat_transpose(X)
    XtX = mat_mul(Xt, X)
    d = len(XtX)
    for i in range(d):
        XtX[i][i] += l2_lambda
    Xty = mat_vec_mul(Xt, y)
    return solve_linear_system(XtX, Xty)


def soft_threshold(z: float, gamma: float) -> float:
    if z > gamma:
        return z - gamma
    if z < -gamma:
        return z + gamma
    return 0.0


def fit_lasso_map(
    X: list[list[float]], y: list[float], l1_lambda: float, n_iters: int = 400
) -> list[float]:
    """Laplace prior Laplace(0, b) => minimize 0.5*||y - Xw||^2 + l1_lambda ||w||_1."""
    n = len(X)
    d = len(X[0])
    w = [0.0] * d
    col_norm_sq = [sum(X[i][j] ** 2 for i in range(n)) for j in range(d)]

    for _ in range(n_iters):
        for j in range(d):
            if col_norm_sq[j] < 1e-12:
                continue
            # Residual excluding feature j
            rho_j = 0.0
            for i in range(n):
                pred_without_j = sum(X[i][k] * w[k] for k in range(d) if k != j)
                rho_j += X[i][j] * (y[i] - pred_without_j)
            w[j] = soft_threshold(rho_j, l1_lambda) / col_norm_sq[j]
    return w


def demo_regression_shrinkage() -> tuple[list[list[float]], list[float]]:
    print("=" * 65)
    print("PART B: Collinear Regression — MLE vs Ridge (L2) vs Lasso (L1)")
    print("=" * 65)
    rng = random.Random(42)

    # True weights: only feature 0 and feature 1 matter; features 2..4 are noise/collinear
    true_w = [3.0, -2.0, 0.0, 0.0, 0.0]
    n_samples = 20
    X: list[list[float]] = []
    y: list[float] = []

    for _ in range(n_samples):
        x0 = rng.gauss(0.0, 1.0)
        x1 = rng.gauss(0.0, 1.0)
        # x2 is nearly identical to x0 (collinear!) -> makes MLE unstable
        x2 = x0 + rng.gauss(0.0, 0.02)
        x3 = rng.gauss(0.0, 1.0)
        x4 = rng.gauss(0.0, 1.0)
        row = [x0, x1, x2, x3, x4]
        target = sum(a * b for a, b in zip(row, true_w)) + rng.gauss(0.0, 0.5)
        X.append(row)
        y.append(target)

    w_mle = fit_ols_mle(X, y)
    w_ridge = fit_ridge_map(X, y, l2_lambda=2.0)
    w_lasso = fit_lasso_map(X, y, l1_lambda=3.0)

    def fmt(vec: list[float]) -> str:
        return "[" + ", ".join(f"{v:6.3f}" for v in vec) + "]"

    print(f"True weights:         {fmt(true_w)}")
    print(f"MLE (OLS):            {fmt(w_mle)}  <- huge opposing weights on x0, x2!")
    print(f"MAP Gaussian (L2=2):  {fmt(w_ridge)}  <- shrinks collinear pair smoothly")
    print(f"MAP Laplace  (L1=3):  {fmt(w_lasso)}  <- drives irrelevant weights to 0.000!\n")
    return X, y


# ---------------------------------------------------------------------------
# 4. Part C: Bayesian Uncertainty & Variance Propagation
# ---------------------------------------------------------------------------

def demo_bayesian_uncertainty(X: list[list[float]], y: list[float]) -> None:
    print("=" * 65)
    print("PART C: Bayesian Posterior Predictive Variance")
    print("=" * 65)
    sigma_noise = 0.5
    tau_prior = 2.0
    precision_noise = 1.0 / (sigma_noise ** 2)
    precision_prior = 1.0 / (tau_prior ** 2)

    Xt = mat_transpose(X)
    XtX = mat_mul(Xt, X)
    d = len(XtX)

    # Posterior precision: S_N^{-1} = precision_prior * I + precision_noise * X^T X
    S_inv = [
        [
            precision_noise * XtX[i][j] + (precision_prior if i == j else 0.0)
            for j in range(d)
        ]
        for i in range(d)
    ]
    S_post = invert_matrix(S_inv)
    Xty = mat_vec_mul(Xt, y)
    rhs = [precision_noise * v for v in Xty]
    m_post = mat_vec_mul(S_post, rhs)

    def predict_with_uncertainty(x_test: list[float]) -> tuple[float, float]:
        mean = sum(m * x for m, x in zip(m_post, x_test))
        # Predictive variance = noise_var + x^T S_post x
        Sx = mat_vec_mul(S_post, x_test)
        epistemic_var = sum(x * sx for x, sx in zip(x_test, Sx))
        total_std = math.sqrt((sigma_noise ** 2) + epistemic_var)
        return mean, total_std

    x_in_dist = [0.5, -0.5, 0.5, 0.1, -0.1]
    x_ood = [5.0, -5.0, 5.0, 4.0, -4.0]

    m_in, std_in = predict_with_uncertainty(x_in_dist)
    m_ood, std_ood = predict_with_uncertainty(x_ood)
    print(f"In-distribution x:  pred = {m_in:6.3f} +/- {std_in:.3f} (low epistemic uncertainty)")
    print(f"Out-of-dist x:      pred = {m_ood:6.3f} +/- {std_ood:.3f} (uncertainty explodes!)")


if __name__ == "__main__":
    demo_coin_updating()
    X_data, y_data = demo_regression_shrinkage()
    demo_bayesian_uncertainty(X_data, y_data)
