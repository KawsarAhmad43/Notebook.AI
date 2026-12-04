"""
Exercise 01.1.1 — Gaussian MLE vs MAP (Gaussian & Laplace Priors) & Beta Updating

Fill in the 4 functions marked with TODO.
Run verification with:
    python exercises/verify_ex_01.py
"""

import math


def gaussian_mle_nll(y_true: list[float], y_pred: list[float], sigma: float = 1.0) -> float:
    """
    Compute the mean negative log-likelihood under a Gaussian noise model:
        p(y | y_hat, sigma) = (1 / sqrt(2*pi*sigma^2)) * exp(-(y - y_hat)^2 / (2*sigma^2))

    Hint:
        For a single sample:
            -log p = 0.5 * log(2 * pi * sigma^2) + (y - y_hat)^2 / (2 * sigma^2)
        Return the average over all n samples.
    """
    # TODO: Implement Gaussian NLL
    raise NotImplementedError


def beta_posterior_update(
    alpha_prior: float, beta_prior: float, successes: int, trials: int
) -> tuple[float, float, float]:
    """
    Perform exact Beta-Binomial Bayesian updating.

    Args:
        alpha_prior: prior alpha > 0
        beta_prior: prior beta > 0
        successes: number of heads / positive outcomes (k)
        trials: total trials (n)

    Returns:
        (alpha_post, beta_post, posterior_mean)
        where posterior_mean = alpha_post / (alpha_post + beta_post).
    """
    # TODO: Implement Beta-Binomial update
    raise NotImplementedError


def fit_ridge_map(X: list[list[float]], y: list[float], l2_lambda: float) -> list[float]:
    """
    Compute MAP weights under a zero-mean Gaussian prior (L2 / Ridge):
        w_MAP = (X^T X + l2_lambda * I)^{-1} X^T y

    Hint:
        1. Compute XtX (d x d) and Xty (length d).
        2. Add l2_lambda to the diagonal of XtX.
        3. Solve XtX @ w = Xty using Gaussian elimination (see implementations/mle_map_bayes.py).
    """
    # TODO: Implement Ridge (Gaussian MAP) closed-form solver
    raise NotImplementedError


def fit_lasso_map(
    X: list[list[float]], y: list[float], l1_lambda: float, n_iters: int = 300
) -> list[float]:
    """
    Compute MAP weights under a zero-mean Laplace prior (L1 / Lasso):
        minimize 0.5 * ||y - X w||_2^2 + l1_lambda * ||w||_1

    Hint (Coordinate Descent):
        Initialize w = [0.0] * d.
        Precompute col_norm_sq[j] = sum_i X[i][j]^2.
        In each iteration, for each feature j:
            rho_j = sum_i X[i][j] * (y[i] - sum_{k != j} X[i][k] * w[k])
            if rho_j > l1_lambda:       w[j] = (rho_j - l1_lambda) / col_norm_sq[j]
            elif rho_j < -l1_lambda:    w[j] = (rho_j + l1_lambda) / col_norm_sq[j]
            else:                       w[j] = 0.0
    """
    # TODO: Implement Lasso (Laplace MAP) coordinate descent
    raise NotImplementedError
