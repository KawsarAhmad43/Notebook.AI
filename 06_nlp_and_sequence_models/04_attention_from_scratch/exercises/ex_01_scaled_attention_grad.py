"""Exercise 06.4.1: Scaled Dot-Product Attention, Causal Masking & Saturation Proof.

Goal:
    1. Implement `softmax_stable` and `causal_mask`.
    2. Implement `scaled_dot_product_attention(Q, K, V, mask=None, scale=True)`.
    3. Implement `softmax_jacobian_norm(probs)` to empirically prove why
       1/sqrt(d_k) scaling prevents vanishing Softmax gradients at d_k=1024.

Run verification:
    python verify_ex_01.py
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple


Matrix = List[List[float]]


def softmax_stable(row: List[float]) -> List[float]:
    """Compute numerically stable softmax on a 1D list of logits (handling -inf)."""
    # TODO:
    # 1. Find `m = max(row)`. If `m == -math.inf`, return `[0.0] * len(row)`.
    # 2. Compute `exps = [0.0 if x == -math.inf else math.exp(x - m) for x in row]`.
    # 3. Divide each entry by `sum(exps)`.
    raise NotImplementedError("Implement softmax_stable")


def causal_mask(seq_len: int) -> Matrix:
    """Return a (seq_len, seq_len) additive mask with 0.0 for j <= i and -inf for j > i."""
    # TODO: Build a 2D list where entry [i][j] is 0.0 if j <= i else -math.inf.
    raise NotImplementedError("Implement causal_mask")


def scaled_dot_product_attention(
    Q: Matrix,
    K: Matrix,
    V: Matrix,
    mask: Optional[Matrix] = None,
    scale: bool = True,
) -> Tuple[Matrix, Matrix]:
    """Compute Attn(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k) + M) @ V.

    Shapes:
        Q: (T_q, d_k), K: (T_k, d_k), V: (T_k, d_v), mask: (T_q, T_k)
    Returns:
        (output of shape (T_q, d_v), attn_weights of shape (T_q, T_k))
    """
    # TODO:
    # 1. Compute raw scores[i][j] = sum_d Q[i][d] * K[j][d].
    # 2. If `scale` is True, divide each score by math.sqrt(len(Q[0])).
    # 3. If `mask` is not None, add mask[i][j] BEFORE softmax!
    # 4. Apply `softmax_stable` to each row to get `attn_weights`.
    # 5. Multiply `attn_weights @ V` to get `output`.
    raise NotImplementedError("Implement scaled_dot_product_attention")


def softmax_jacobian_norm(probs: List[float]) -> float:
    """Compute Frobenius norm of Softmax Jacobian: J_ij = p_i * (delta_ij - p_j)."""
    # TODO:
    # Sum `(p_i * ((1.0 if i == j else 0.0) - p_j)) ** 2` over all i, j
    # and return math.sqrt(total).
    raise NotImplementedError("Implement softmax_jacobian_norm")
