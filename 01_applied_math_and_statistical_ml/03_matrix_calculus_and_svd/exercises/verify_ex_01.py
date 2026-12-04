"""
Verification suite for Exercise 01.3.1 (ex_01_svd_lora.py).
Run:
    python 01_applied_math_and_statistical_ml/03_matrix_calculus_and_svd/exercises/verify_ex_01.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_svd_lora as ex  # noqa: E402


def test_vjp_linear() -> None:
    W = [[1.0, 2.0, -1.0], [0.5, -3.0, 4.0]]
    v = [2.0, -1.0]
    got = ex.vjp_linear(W, v)
    expected = [1.5, 7.0, -6.0]
    for a, b in zip(got, expected):
        assert abs(a - b) < 1e-9, f"Expected {expected}, got {got}"


def test_truncated_svd_and_eckart_young() -> None:
    rng = random.Random(42)
    m, n = 10, 8
    B = [[rng.gauss(0.0, 1.0) for _ in range(2)] for _ in range(m)]
    A_fac = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(2)]
    W = [[sum(B[i][r] * A_fac[r][j] for r in range(2)) for j in range(n)] for i in range(m)]

    U1, S1, Vt1 = ex.truncated_svd(W, k=1)
    U2, S2, Vt2 = ex.truncated_svd(W, k=2)

    assert S2[0] >= S2[1] >= 0.0, f"Singular values must be descending: {S2}"

    # Check orthonormality of Vt2 rows
    row_dot = sum(Vt2[0][j] * Vt2[1][j] for j in range(n))
    assert abs(row_dot) < 1e-3, f"Right singular vectors must be orthogonal, dot={row_dot}"

    W1 = ex.reconstruct_low_rank(U1, S1, Vt1)
    W2 = ex.reconstruct_low_rank(U2, S2, Vt2)
    err1 = ex.relative_frobenius_error(W, W1)
    err2 = ex.relative_frobenius_error(W, W2)

    assert err2 < err1, f"Rank-2 error ({err2}) must be < Rank-1 error ({err1})"
    assert err2 < 1e-3, f"Exact rank-2 matrix should reconstruct with <1e-3 error, got {err2}"


if __name__ == "__main__":
    tests = [
        ("VJP Linear Layer", test_vjp_linear),
        ("Truncated SVD & Eckart-Young Error", test_truncated_svd_and_eckart_young),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print("\nAll 01.03 verification checks passed!")
