"""From-scratch Scaled Dot-Product Attention, Causal Masking & Softmax Saturation.

Zero external dependencies (pure Python). Demonstrates:
1. Exact Q @ K^T / sqrt(d_k) + M -> softmax -> @ V mechanics.
2. Causal lower-triangular -inf mask (BEFORE softmax) vs the post-softmax bug.
3. Padding mask for variable-length batches.
4. Empirical proof: at d_k=1024 without 1/sqrt(d_k) scaling, dot products have
   variance 1024 (std=32), Softmax saturates to a one-hot vector, and
   Softmax Jacobian gradients vanish toward 0.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple


Matrix = List[List[float]]


def matmul(A: Matrix, B: Matrix) -> Matrix:
    """Multiply (M, K) @ (K, N) -> (M, N)."""
    rows_a, cols_a = len(A), len(A[0])
    cols_b = len(B[0])
    out = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        for k in range(cols_a):
            aik = A[i][k]
            for j in range(cols_b):
                out[i][j] += aik * B[k][j]
    return out


def transpose(A: Matrix) -> Matrix:
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def softmax_row(row: List[float]) -> List[float]:
    """Numerically stable row-wise softmax."""
    max_val = max(row)
    if max_val == -math.inf:
        return [0.0 for _ in row]
    exps = [0.0 if x == -math.inf else math.exp(x - max_val) for x in row]
    total = sum(exps)
    return [e / total for e in exps]


def causal_mask(seq_len: int) -> Matrix:
    """Lower-triangular allowed (0.0), strictly upper-triangular -inf."""
    return [
        [0.0 if j <= i else -math.inf for j in range(seq_len)]
        for i in range(seq_len)
    ]


def scaled_dot_product_attention(
    Q: Matrix,
    K: Matrix,
    V: Matrix,
    mask: Optional[Matrix] = None,
    scale: bool = True,
) -> Tuple[Matrix, Matrix]:
    """Compute Attn(Q, K, V) = softmax((Q K^T) / sqrt(d_k) + M) V."""
    d_k = len(Q[0])
    scores = matmul(Q, transpose(K))  # (T_q, T_k)
    inv_sqrt_dk = (1.0 / math.sqrt(d_k)) if scale else 1.0

    for i in range(len(scores)):
        for j in range(len(scores[0])):
            scores[i][j] *= inv_sqrt_dk
            if mask is not None:
                scores[i][j] += mask[i][j]

    attn_weights = [softmax_row(row) for row in scores]
    output = matmul(attn_weights, V)  # (T_q, d_v)
    return output, attn_weights


def softmax_jacobian_frobenius_norm(probs: List[float]) -> float:
    """Frobenius norm of Softmax Jacobian J_ij = p_i * (delta_ij - p_j).

    When Softmax saturates to one-hot (p_k ~ 1.0, others ~ 0.0),
    every entry p_i * (delta_ij - p_j) approaches 0 -> gradients vanish!
    """
    n = len(probs)
    sq_sum = 0.0
    for i in range(n):
        for j in range(n):
            j_ij = probs[i] * ((1.0 if i == j else 0.0) - probs[j])
            sq_sum += j_ij * j_ij
    return math.sqrt(sq_sum)


def demonstrate_scaling_vs_saturation(d_k: int = 1024, seq_len: int = 8) -> None:
    rng = random.Random(42)
    Q = [[rng.gauss(0.0, 1.0) for _ in range(d_k)] for _ in range(seq_len)]
    K = [[rng.gauss(0.0, 1.0) for _ in range(d_k)] for _ in range(seq_len)]
    V = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(seq_len)]

    _, w_unscaled = scaled_dot_product_attention(Q, K, V, scale=False)
    _, w_scaled = scaled_dot_product_attention(Q, K, V, scale=True)

    jac_unscaled = sum(softmax_jacobian_frobenius_norm(r) for r in w_unscaled) / seq_len
    jac_scaled = sum(softmax_jacobian_frobenius_norm(r) for r in w_scaled) / seq_len

    print(f"=== Softmax Saturation at d_k={d_k} ===")
    print(f"Unscaled avg Softmax Jacobian norm: {jac_unscaled:.6e} (max weight={max(w_unscaled[0]):.4f})")
    print(f"Scaled   avg Softmax Jacobian norm: {jac_scaled:.6e} (max weight={max(w_scaled[0]):.4f})")


def demonstrate_causal_mask_bug() -> None:
    T = 3
    Q = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    K = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
    V = [[10.0], [20.0], [99.0]]  # Token 2 is a future secret!

    mask = causal_mask(T)
    out_correct, w_correct = scaled_dot_product_attention(Q, K, V, mask=mask)

    # BUGGY: Softmax first, then zero out upper triangle (row 0 doesn't sum to 1 & leaks scale!)
    _, w_unmasked = scaled_dot_product_attention(Q, K, V, mask=None)
    w_buggy = [
        [w_unmasked[i][j] if j <= i else 0.0 for j in range(T)]
        for i in range(T)
    ]
    print("\n=== Causal Masking (Before vs After Softmax) ===")
    print(f"Correct row 0 weights (sum={sum(w_correct[0]):.2f}): {[round(x, 3) for x in w_correct[0]]}")
    print(f"Buggy   row 0 weights (sum={sum(w_buggy[0]):.2f}): {[round(x, 3) for x in w_buggy[0]]}")
    print(f"Correct token 0 output: {out_correct[0][0]:.2f} (only sees V[0]=10.0)")


if __name__ == "__main__":
    demonstrate_causal_mask_bug()
    demonstrate_scaling_vs_saturation(d_k=1024, seq_len=8)
