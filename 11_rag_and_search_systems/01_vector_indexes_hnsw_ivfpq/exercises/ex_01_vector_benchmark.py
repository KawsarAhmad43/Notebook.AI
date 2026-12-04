"""
Exercise 11.1.1: Vector Index Internals, PQ RAM Budgeting & Recall@10 Benchmark.

Complete the 4 TODO functions below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import math
import time
from typing import List, Sequence, Tuple


Vector = List[float]


def l2_normalize(v: Sequence[float]) -> Vector:
    """
    TODO 1: Return the L2-normalized unit vector for `v`.
    Hint:
      1. Compute norm = sqrt(sum(x*x for x in v)).
      2. If norm == 0.0, return [0.0] * len(v) to avoid ZeroDivisionError.
      3. Otherwise return [x / norm for x in v].
    """
    raise NotImplementedError("Implement l2_normalize")


def compute_pq_ram_bytes(
    num_vectors: int, m_subspaces: int, bits_per_code: int = 8
) -> int:
    """
    TODO 2: Compute total RAM in bytes for Product Quantization codes.
    Formula: RAM_PQ = N * M_subspaces * (bits / 8)
    Example: 100,000,000 vectors, M=64 subspaces, 8 bits -> 6,400,000,000 bytes (~5.96 GB).
    """
    raise NotImplementedError("Implement compute_pq_ram_bytes")


def pq_asymmetric_distance(
    q_residual: Sequence[float],
    pq_codes: Sequence[int],
    codebooks: Sequence[Sequence[Sequence[float]]],
) -> float:
    """
    TODO 3: Compute Asymmetric Distance Computation (ADC) squared L2 distance
    between a raw query residual vector and a PQ-compressed database vector.

    Args:
      q_residual: length D vector (query - coarse_centroid).
      pq_codes:   length M tuple/list of centroid indices, one per subspace.
      codebooks:  shape [M][K_sub][sub_dim] list of subspace centroids.

    Hint:
      - sub_dim = len(q_residual) // len(pq_codes)
      - For each subspace m in range(len(pq_codes)):
          q_sub = q_residual[m * sub_dim : (m + 1) * sub_dim]
          centroid = codebooks[m][pq_codes[m]]
          Add sum((a - b)**2 for a, b in zip(q_sub, centroid)) to total distance.
    """
    raise NotImplementedError("Implement pq_asymmetric_distance")


def compute_recall_and_p95(
    approx_lists: Sequence[Sequence[int]],
    exact_lists: Sequence[Sequence[int]],
    latencies_ms: Sequence[float],
    k: int = 10,
) -> Tuple[float, float]:
    """
    TODO 4: Return (mean_recall_at_k, p95_latency_ms).

    Hint:
      - Recall@K for one query = len(set(approx[:k]) & set(exact[:k])) / len(set(exact[:k]))
      - Sort latencies_ms ascending. Index for P95 = min(int(0.95 * len(s)), len(s) - 1).
    """
    raise NotImplementedError("Implement compute_recall_and_p95")
