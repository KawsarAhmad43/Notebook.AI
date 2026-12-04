"""Exercise 06.3.1: BPTT Vanishing Gradients, Gradient Clipping & LSTM Highway.

Goal:
    1. Implement `rnn_step_backward` to compute the Jacobian step dL/dh_{t-1}.
    2. Implement `lstm_cell_step` (additive cell-state highway c_t = f_t * c_{t-1} + i_t * g_t).
    3. Implement `clip_grad_norm` to prevent exploding gradients.
    4. (Optional if PyTorch is installed) Run Seq2Seq GRU reversal at T=10, 30, 80.

Run verification:
    python verify_ex_01.py
"""

from __future__ import annotations

import math
from typing import List, Tuple


def rnn_step_backward(
    grad_h_t: List[float], h_t: List[float], W_hh: List[List[float]]
) -> List[float]:
    """Compute dL/dh_{t-1} = W_hh^T @ (grad_h_t * (1 - h_t^2)).

    Args:
        grad_h_t: Upstream gradient dL/dh_t of length H.
        h_t: Hidden state at step t (after tanh), length H.
        W_hh: Recurrent weight matrix of shape (H, H).

    Returns:
        grad_h_prev of length H.
    """
    # TODO:
    # 1. Compute local tanh derivative: d_pre[i] = grad_h_t[i] * (1.0 - h_t[i] ** 2)
    # 2. Multiply by W_hh^T: grad_h_prev[j] = sum_i W_hh[i][j] * d_pre[i]
    raise NotImplementedError("Implement rnn_step_backward")


def lstm_cell_step(
    c_prev: float, f_gate: float, i_gate: float, g_candidate: float
) -> float:
    """Compute scalar LSTM cell state update: c_t = f_gate * c_prev + i_gate * g_candidate."""
    # TODO: Implement the additive cell-state update.
    raise NotImplementedError("Implement lstm_cell_step")


def clip_grad_norm(grads: List[float], max_norm: float) -> Tuple[List[float], float]:
    """Scale `grads` in-place/out-of-place if ||grads||_2 > max_norm.

    Returns:
        (clipped_grads, original_norm)
    """
    # TODO:
    # 1. Compute total_norm = math.sqrt(sum(g * g for g in grads)).
    # 2. If total_norm > max_norm and total_norm > 0:
    #    scale = max_norm / total_norm
    #    return [g * scale for g in grads], total_norm
    # 3. Otherwise return list(grads), total_norm.
    raise NotImplementedError("Implement clip_grad_norm")
