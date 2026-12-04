"""
Exercise 01.3.1 — VJP, Truncated SVD Compression & Pseudoinverse

Fill in the 4 functions marked with TODO.
Run verification with:
    python 01_applied_math_and_statistical_ml/03_matrix_calculus_and_svd/exercises/verify_ex_01.py
"""

import math
import random


def vjp_linear(W: list[list[float]], v: list[float]) -> list[float]:
    """
    Compute the Vector-Jacobian Product v^T W for y = W x, where:
        W has shape [m, n]
        v has shape [m] (upstream gradient dL/dy)
    Returns:
        dL/dx of shape [n], computed directly without materializing W^T.
    """
    # TODO: Implement vjp_linear
    raise NotImplementedError


def truncated_svd(
    A: list[list[float]], k: int, n_iters: int = 250
) -> tuple[list[list[float]], list[float], list[list[float]]]:
    """
    Compute top-k SVD A_k = U_k diag(S_k) Vt_k using power iteration + deflation.

    Returns:
        U_k:  shape [m, k] (orthonormal columns)
        S_k:  shape [k]    (descending singular values >= 0)
        Vt_k: shape [k, n] (orthonormal rows)

    Hint:
        For each component r in 0..k-1:
        1. Start with a random unit vector v of length n.
        2. Repeat n_iters times: v = normalize(A_res^T @ (A_res @ v)).
        3. sigma = norm2(A_res @ v); u = (A_res @ v) / sigma (if sigma > 1e-15).
        4. Deflate: A_res[i][j] -= sigma * u[i] * v[j].
    """
    # TODO: Implement truncated_svd
    raise NotImplementedError


def reconstruct_low_rank(
    U_k: list[list[float]], S_k: list[float], Vt_k: list[list[float]]
) -> list[list[float]]:
    """
    Reconstruct A_k = sum_{r=0}^{k-1} S_k[r] * U_k[:, r] * Vt_k[r, :].
    """
    # TODO: Implement reconstruct_low_rank
    raise NotImplementedError


def relative_frobenius_error(A: list[list[float]], A_k: list[list[float]]) -> float:
    """
    Return ||A - A_k||_F / ||A||_F.
    """
    # TODO: Implement relative_frobenius_error
    raise NotImplementedError
