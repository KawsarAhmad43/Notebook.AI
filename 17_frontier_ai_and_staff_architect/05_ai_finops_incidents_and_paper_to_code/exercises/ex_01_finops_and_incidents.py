"""Exercise 17.05 — AI FinOps & Production Incident Forensics.

Complete the three functions below, then run:
  python 17_frontier_ai_and_staff_architect/05_ai_finops_incidents_and_paper_to_code/exercises/verify_ex_01.py
"""

from __future__ import annotations

import math


def compute_cost_per_1m(gpu_hourly_usd: float, tok_per_sec: float) -> float:
    """Return USD cost per 1,000,000 generated tokens."""
    raise NotImplementedError("Implement compute_cost_per_1m")


def compute_cascade_cost_1m(
    small_cost_1m: float,
    large_cost_1m: float,
    small_share: float,
    cache_hit_rate: float,
) -> float:
    """Return blended USD cost per 1M tokens after cache hits (cost=0) and small/large routing."""
    raise NotImplementedError("Implement compute_cascade_cost_1m")


def detect_incidents(
    index_version: str,
    query_version: str,
    feature_row: list[float],
    tokens_used: int,
    token_budget: int,
) -> list[str]:
    """Return a sorted list of triggered incident codes from:
    - 'EMBEDDING_MISMATCH' if index_version != query_version
    - 'FEATURE_NAN' if any value in feature_row is NaN
    - 'BUDGET_EXCEEDED' if tokens_used > token_budget
    """
    raise NotImplementedError("Implement detect_incidents")
