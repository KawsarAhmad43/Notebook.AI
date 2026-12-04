"""
Exercise 01.2.1 — Information Theory Losses & Forward vs Reverse KL

Fill in the 4 functions marked with TODO.
Run verification with:
    python 01_applied_math_and_statistical_ml/02_information_theory_losses/exercises/verify_ex_01.py
"""

import math

EPS = 1e-12


def entropy(p: list[float]) -> float:
    """
    Compute Shannon entropy in nats: H(P) = -sum_i p_i * log(p_i).
    Hint: skip terms where p_i <= 0 (since 0 * log(0) = 0).
    """
    # TODO: Implement Shannon entropy
    raise NotImplementedError


def cross_entropy(p: list[float], q: list[float]) -> float:
    """
    Compute Cross-Entropy in nats: H(P, Q) = -sum_i p_i * log(max(q_i, EPS)).
    """
    # TODO: Implement Cross-Entropy
    raise NotImplementedError


def kl_divergence(p: list[float], q: list[float]) -> float:
    """
    Compute KL(P || Q) = sum_i p_i * log(p_i / max(q_i, EPS)) for p_i > 0.
    """
    # TODO: Implement KL divergence
    raise NotImplementedError


def js_divergence(p: list[float], q: list[float]) -> float:
    """
    Compute Jensen-Shannon Divergence:
        M = 0.5 * (P + Q)
        JSD(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    """
    # TODO: Implement Jensen-Shannon divergence
    raise NotImplementedError


def fit_gaussian_kl(
    grid_x: list[float],
    p_vals: list[float],
    mode: str,
    init_mu: float = 1.0,
    init_log_sigma: float = 0.0,
    lr: float = 0.1,
    steps: int = 350,
) -> tuple[float, float]:
    """
    Fit a unimodal Gaussian Q = N(mu, exp(log_sigma)^2) to discrete target p_vals
    on grid_x under either 'forward' (KL(P||Q)) or 'reverse' (KL(Q||P)).

    Returns:
        (mu, sigma) after optimization.

    Hint:
        1. Normalize Q on grid_x:
           q_raw[i] = exp(-0.5 * ((x - mu) / sigma)^2) / (sigma * sqrt(2*pi))
           q_vals = [v / max(sum(q_raw), EPS) for v in q_raw]
        2. Define loss(mu, log_sigma) calling kl_divergence(p_vals, q_vals) for 'forward'
           and kl_divergence(q_vals, p_vals) for 'reverse'.
        3. Use central finite differences (h = 1e-4) to update mu and log_sigma via GD.
    """
    # TODO: Implement Forward/Reverse KL Gaussian fitting
    raise NotImplementedError
