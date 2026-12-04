"""
Automated verification for Exercise 11.1.1 (ex_01_vector_benchmark.py).
Run: python verify_ex_01.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "implementations"))
)

import ex_01_vector_benchmark as ex  # noqa: E402
from vector_indexes_scratch import (  # noqa: E402
    FlatIndex,
    HNSWIndex,
    IVFPQIndex,
    dot_product,
    generate_clustered_vectors,
    l2_distance_sq,
)


def test_l2_normalize_and_metric_equivalence() -> None:
    v = [3.0, 4.0]
    u = ex.l2_normalize(v)
    assert math.isclose(u[0], 0.6, rel_tol=1e-6)
    assert math.isclose(u[1], 0.8, rel_tol=1e-6)
    assert ex.l2_normalize([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]

    # Verify ||a - b||^2 == 2 - 2 <a, b> for unit vectors
    a = ex.l2_normalize([1.0, 2.0, 3.0])
    b = ex.l2_normalize([-1.0, 4.0, 0.5])
    assert math.isclose(l2_distance_sq(a, b), 2.0 - 2.0 * dot_product(a, b), abs_tol=1e-6)
    print("[PASS] l2_normalize & Cosine/L2 equivalence")


def test_pq_ram_bytes() -> None:
    ram = ex.compute_pq_ram_bytes(100_000_000, m_subspaces=64, bits_per_code=8)
    assert ram == 6_400_000_000, f"Expected 6400000000, got {ram}"
    ram_4bit = ex.compute_pq_ram_bytes(1_000, m_subspaces=16, bits_per_code=4)
    assert ram_4bit == 8_000, f"Expected 8000, got {ram_4bit}"
    print("[PASS] compute_pq_ram_bytes")


def test_pq_asymmetric_distance() -> None:
    q_res = [1.0, 0.0, 0.0, 2.0]
    codebooks = [
        [[0.0, 0.0], [1.0, 1.0]],  # subspace 0
        [[0.0, 1.0], [3.0, 2.0]],  # subspace 1
    ]
    # Pick centroid 1 in sub 0 -> (1-1)^2 + (0-1)^2 = 1.0
    # Pick centroid 0 in sub 1 -> (0-0)^2 + (2-1)^2 = 1.0
    dist = ex.pq_asymmetric_distance(q_res, [1, 0], codebooks)
    assert math.isclose(dist, 2.0, abs_tol=1e-6), f"Expected 2.0, got {dist}"
    print("[PASS] pq_asymmetric_distance")


def test_recall_and_p95() -> None:
    approx = [[1, 2, 3, 99], [4, 5, 88, 77]]
    exact = [[1, 2, 3, 4], [4, 5, 6, 7]]
    lats = [float(i) for i in range(1, 101)]  # 1..100 ms
    rec, p95 = ex.compute_recall_and_p95(approx, exact, lats, k=4)
    assert math.isclose(rec, 0.625, abs_tol=1e-6), f"Expected 0.625, got {rec}"
    assert p95 >= 95.0, f"Expected p95 >= 95.0, got {p95}"
    print("[PASS] compute_recall_and_p95")


if __name__ == "__main__":
    test_l2_normalize_and_metric_equivalence()
    test_pq_ram_bytes()
    test_pq_asymmetric_distance()
    test_recall_and_p95()
    print("\nAll 11.01 exercises passed!")
