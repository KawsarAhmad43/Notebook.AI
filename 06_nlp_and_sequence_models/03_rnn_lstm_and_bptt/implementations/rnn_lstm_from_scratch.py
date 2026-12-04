"""From-scratch Elman RNN vs LSTM BPTT (Backpropagation Through Time).

Zero external dependencies (pure Python). Demonstrates:
1. Sequential O(T) recurrence: h_t depends on h_{t-1}, blocking parallel training.
2. BPTT Jacobian product: dh_T / dh_1 = prod_{t=2}^T diag(1 - h_t^2) @ W_hh
   causing exponential vanishing (or exploding) gradients over long T.
3. LSTM additive cell-state highway: c_t = f_t * c_{t-1} + i_t * g_t
   preserving gradient flow when forget gate f_t ~ 1.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple


def tanh(x: float) -> float:
    return math.tanh(x)


def dtanh(y: float) -> float:
    """Derivative of tanh given output y = tanh(x): 1 - y^2."""
    return 1.0 - y * y


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def matvec(W: List[List[float]], v: List[float]) -> List[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in W]


def vec_norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def elman_rnn_bptt_grad_norms(
    T: int, hidden_dim: int = 4, w_scale: float = 0.5, seed: int = 7
) -> List[float]:
    """Compute ||dL/dh_t|| at each step t = T..1 for an Elman RNN.

    Forward: h_t = tanh(W_hh @ h_{t-1} + x_t)
    Backward: dL/dh_{t-1} = W_hh^T @ (dL/dh_t * (1 - h_t^2))
    """
    rng = random.Random(seed)
    W_hh = [
        [rng.uniform(-w_scale, w_scale) for _ in range(hidden_dim)]
        for _ in range(hidden_dim)
    ]
    xs = [
        [rng.uniform(-0.5, 0.5) for _ in range(hidden_dim)]
        for _ in range(T)
    ]

    # Forward pass (must store every h_t for BPTT)
    hs: List[List[float]] = [[0.0] * hidden_dim]
    for t in range(T):
        pre = matvec(W_hh, hs[-1])
        h_t = [tanh(pre[i] + xs[t][i]) for i in range(hidden_dim)]
        hs.append(h_t)

    # Backward pass from loss at final step T: dL/dh_T = [1, 1, ..., 1]
    grad_h = [1.0] * hidden_dim
    norms = [0.0] * T
    for t in range(T, 0, -1):
        norms[t - 1] = vec_norm(grad_h)
        # Local tanh derivative: diag(1 - h_t^2)
        d_pre = [grad_h[i] * dtanh(hs[t][i]) for i in range(hidden_dim)]
        # Propagate through W_hh^T
        next_grad = [0.0] * hidden_dim
        for j in range(hidden_dim):
            next_grad[j] = sum(W_hh[i][j] * d_pre[i] for i in range(hidden_dim))
        grad_h = next_grad
    return norms


def lstm_cell_highway_grad_norms(
    T: int, forget_bias: float = 2.0
) -> List[float]:
    """Compute ||dL/dc_t|| along the LSTM cell-state highway.

    In an LSTM, c_t = f_t * c_{t-1} + i_t * g_t.
    Therefore dc_t / dc_{t-1} = f_t (elementwise!).
    With forget_bias = 2.0, sigmoid(2.0) ~ 0.88, avoiding tanh squashing.
    """
    f_gate = sigmoid(forget_bias)
    grad_c = 1.0
    norms = [0.0] * T
    for t in range(T, 0, -1):
        norms[t - 1] = abs(grad_c)
        grad_c = grad_c * f_gate
    return norms


def clip_grad_norm(grads: List[float], max_norm: float) -> Tuple[List[float], float]:
    """Global L2 gradient clipping (pure-Python equivalent of clip_grad_norm_)."""
    total_norm = vec_norm(grads)
    if total_norm > max_norm and total_norm > 0.0:
        scale = max_norm / total_norm
        return [g * scale for g in grads], total_norm
    return list(grads), total_norm


if __name__ == "__main__":
    T = 30
    rnn_vanish = elman_rnn_bptt_grad_norms(T=T, w_scale=0.5)
    rnn_explode = elman_rnn_bptt_grad_norms(T=T, w_scale=1.8)
    lstm_grads = lstm_cell_highway_grad_norms(T=T, forget_bias=2.5)

    print(f"=== BPTT Gradient Flow over T={T} steps ===")
    print(f"Elman RNN (w=0.5, vanishing):  t=30 -> {rnn_vanish[-1]:.4e}, t=1 -> {rnn_vanish[0]:.4e}")
    print(f"Elman RNN (w=1.8, exploding):  t=30 -> {rnn_explode[-1]:.4e}, t=1 -> {rnn_explode[0]:.4e}")
    print(f"LSTM Cell Highway (f_bias=2.5): t=30 -> {lstm_grads[-1]:.4e}, t=1 -> {lstm_grads[0]:.4e}")

    clipped, orig = clip_grad_norm([30.0, 40.0], max_norm=5.0)
    print(f"\nGrad clipping: orig_norm={orig:.1f} -> clipped={clipped} (norm={vec_norm(clipped):.1f})")
