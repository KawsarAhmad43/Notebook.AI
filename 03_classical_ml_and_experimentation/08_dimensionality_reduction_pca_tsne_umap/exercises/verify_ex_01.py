"""
Verification suite for Exercise 03.8.1 (ex_01_dim_reduction.py).
Run:
    python exercises/verify_ex_01.py
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import ex_01_dim_reduction as ex


def test_pca():
    # Data lies mostly along y = 2x + small noise
    rng = random.Random(42)
    X = []
    for _ in range(40):
        t = rng.uniform(-3.0, 3.0)
        X.append([t, 2.0 * t + rng.gauss(0, 0.05), rng.gauss(0, 0.05)])

    Z, comps, rec_mse = ex.pca_fit_transform(X, n_components=1)
    assert len(Z) == 40 and len(Z[0]) == 1
    assert len(comps) == 1 and len(comps[0]) == 3
    assert rec_mse < 0.01, f"Expected tiny reconstruction MSE on 1D line, got {rec_mse}"
    print(f"[PASS] pca_fit_transform (1D reconstruction MSE={rec_mse:.6f})")


def test_fisher_lda():
    X = [[0.0, 0.0], [0.2, -0.1], [-0.1, 0.2], [4.0, 4.0], [4.2, 3.9], [3.9, 4.2]]
    y = [0, 0, 0, 1, 1, 1]
    w, proj = ex.fisher_lda_1d(X, y)
    assert len(w) == 2 and math.isclose(sum(v * v for v in w), 1.0, rel_tol=1e-4)
    c0_mean = sum(proj[:3]) / 3
    c1_mean = sum(proj[3:]) / 3
    assert abs(c1_mean - c0_mean) > 4.0, "Classes should be well separated after LDA"
    print(f"[PASS] fisher_lda_1d (class separation={abs(c1_mean - c0_mean):.2f})")


def test_student_t_q():
    Y = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    Q = ex.student_t_q_matrix(Y)
    assert len(Q) == 3 and len(Q[0]) == 3
    assert Q[0][0] == 0.0 and Q[1][1] == 0.0
    total = sum(Q[i][j] for i in range(3) for j in range(3))
    assert math.isclose(total, 1.0, rel_tol=1e-6), f"Q must sum to 1.0, got {total}"
    assert Q[0][1] > Q[1][2], "Closer points must have higher Student-t affinity"
    print("[PASS] student_t_q_matrix")


if __name__ == "__main__":
    test_pca()
    test_fisher_lda()
    test_student_t_q()
    print("\nAll 03.08 verification checks passed!")
