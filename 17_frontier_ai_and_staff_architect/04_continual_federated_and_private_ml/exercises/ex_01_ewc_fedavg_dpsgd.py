"""Exercise 17.04 — EWC Penalty, FedAvg Aggregation & DP-SGD Per-Sample Clipping.

Complete the three functions below, then run:
  python 17_frontier_ai_and_staff_architect/04_continual_federated_and_private_ml/exercises/verify_ex_01.py
"""

from __future__ import annotations

import math


def ewc_penalty_grad(
    theta: list[float],
    theta_old: list[float],
    fisher: list[float],
    lam: float,
) -> list[float]:
    """Return gradient of (lam / 2) * sum_i fisher[i] * (theta[i] - theta_old[i])^2."""
    raise NotImplementedError("Implement ewc_penalty_grad")


def fedavg_aggregate(client_weights: list[list[float]], client_sizes: list[int]) -> list[float]:
    """Return weighted average of client weight vectors proportional to client_sizes."""
    raise NotImplementedError("Implement fedavg_aggregate")


def dp_sgd_clipped_sum(per_sample_grads: list[list[float]], max_norm: float) -> list[float]:
    """Clip EACH sample gradient to L2 norm <= max_norm, then return their sum vector."""
    raise NotImplementedError("Implement dp_sgd_clipped_sum")
