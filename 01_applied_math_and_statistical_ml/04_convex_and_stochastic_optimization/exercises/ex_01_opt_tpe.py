"""
Exercise 01.4.1 — Momentum, KKT Slackness, TPE Sampler & MedianPruner

Fill in the 4 functions marked with TODO.
Run verification with:
    python 01_applied_math_and_statistical_ml/04_convex_and_stochastic_optimization/exercises/verify_ex_01.py
"""

import math
import random
import statistics


def gd_with_momentum_step(
    params: list[float],
    grads: list[float],
    velocity: list[float],
    lr: float,
    beta: float = 0.9,
) -> tuple[list[float], list[float]]:
    """
    Perform one step of classical momentum GD:
        v_new[i] = beta * velocity[i] + grads[i]
        p_new[i] = params[i] - lr * v_new[i]
    Returns:
        (p_new, v_new)
    """
    # TODO: Implement momentum update step
    raise NotImplementedError


def check_kkt_complementary_slackness(
    g_vals: list[float], lambdas: list[float], tol: float = 1e-6
) -> bool:
    """
    Check KKT feasibility and complementary slackness for inequality constraints g_i(x) <= 0:
      1. Primal feasibility: g_i <= tol for all i
      2. Dual feasibility:   lambda_i >= -tol for all i
      3. Complementary slackness: |lambda_i * g_i| <= tol for all i
    """
    # TODO: Implement KKT check
    raise NotImplementedError


def should_prune_median(
    step: int, current_loss: float, history_by_step: dict[int, list[float]]
) -> bool:
    """
    Return True if len(history_by_step.get(step, [])) >= 4 AND
    current_loss > statistics.median(history_by_step[step]).
    """
    # TODO: Implement MedianPruner logic
    raise NotImplementedError


def tpe_suggest_1d(
    trials: list[tuple[float, float]],
    low: float,
    high: float,
    rng: random.Random,
    gamma: float = 0.25,
    n_candidates: int = 40,
) -> float:
    """
    1D Tree-structured Parzen Estimator (TPE) suggestion:
      - If len(trials) < 6, return rng.uniform(low, high).
      - Sort trials by loss ascending; split into top n_good = max(2, int(ceil(gamma * N)))
        and bad = remaining trials.
      - Fit 1D Gaussian KDEs l(x) on good_x and g(x) on bad_x.
      - Evaluate n_candidates points (mix of sampling near good_x and uniform) and
        return the candidate maximizing l(x) / (g(x) + 1e-12).
    """
    # TODO: Implement 1D TPE suggestion
    raise NotImplementedError
