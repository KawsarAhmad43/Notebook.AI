"""
Exercise 15.4.1 — Latency Percentiles, Semantic Cache, Cascade Routing & PSI Drift.

Complete the 4 functions/methods marked with TODO, then run:
    python verify_ex_01.py
"""

import math


def compute_percentile(samples: list[float], p: float) -> float:
    """
    Compute the p-th percentile (0 < p <= 100) from a non-empty list of numbers
    using nearest-rank: index = ceil((p / 100) * N) - 1 on the sorted list.
    """
    # TODO: Implement nearest-rank percentile
    raise NotImplementedError("Complete compute_percentile")


def cosine_sim(a: list[float], b: list[float]) -> float:
    """
    Compute cosine similarity between two equal-length vectors.
    Return 0.0 if either vector has zero norm.
    """
    # TODO: Implement cosine similarity
    raise NotImplementedError("Complete cosine_sim")


def compute_psi_from_probs(expected_probs: list[float], actual_probs: list[float], eps: float = 1e-6) -> float:
    """
    Compute Population Stability Index (PSI) given aligned bin probability lists:
      PSI = sum_i (a_i - e_i) * ln(a_i / e_i)
    Clamp each probability to at least `eps` before taking ln(a_i / e_i).
    """
    # TODO: Implement PSI from bin probabilities
    raise NotImplementedError("Complete compute_psi_from_probs")


def route_cascade_cost(
    confidences: list[float],
    threshold: float = 0.85,
    small_cost: float = 1.0,
    large_cost: float = 10.0,
) -> tuple[float, float]:
    """
    Given a list of small-model confidence scores for N requests:
    - Every request pays `small_cost`.
    - Requests with confidence < `threshold` escalate to the large model and ALSO pay `large_cost`.
    Return (total_cost, savings_fraction_vs_all_large).
    """
    # TODO: Return (total_cost, savings_fraction)
    raise NotImplementedError("Complete route_cascade_cost")
