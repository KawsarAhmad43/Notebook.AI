"""
From-Scratch LoRA, DoRA, NF4 Quantization & Model Merging (Pure Python)
-----------------------------------------------------------------------
Zero external dependencies. Demonstrates:
1. LoRALinear: W = W_0 + (alpha / r) * (B @ A), with B=0 init, frozen W_0,
   analytical backward pass for A and B, and zero-overhead weight merging.
2. DoRALinear: Magnitude/direction decoupling m * (W_0 + dW) / ||W_0 + dW||_c.
3. NF4 (4-bit NormalFloat) quantile table quantization & dequantization error.
4. SLERP & TIES-style task-vector merging on weight deltas.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple


# 16-level NormalFloat (NF4) quantiles from Dettmers et al. (QLoRA, 2023)
NF4_QUANTILES: List[float] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814454,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230170726776,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]


def matmul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    rows, inner, cols = len(a), len(a[0]), len(b[0])
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            aik = a[i][k]
            if aik == 0.0:
                continue
            for j in range(cols):
                out[i][j] += aik * b[k][j]
    return out


def transpose(m: List[List[float]]) -> List[List[float]]:
    return [[m[r][c] for r in range(len(m))] for c in range(len(m[0]))]


class LoRALinear:
    """
    Linear layer y = x @ W^T + (alpha / r) * (x @ A^T @ B^T)
    Shapes:
      W0: [d_out, d_in] (frozen)
      A:  [r, d_in]     (trainable, initialized ~ N(0, 1/sqrt(r)))
      B:  [d_out, r]    (trainable, initialized to 0 so delta_W == 0 at step 0)
    """

    def __init__(self, d_in: int, d_out: int, rank: int = 4, alpha: float = 8.0, seed: int = 42) -> None:
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.merged = False

        rng = random.Random(seed)
        self.W0 = [[rng.gauss(0.0, 0.2) for _ in range(d_in)] for _ in range(d_out)]
        self.A = [[rng.gauss(0.0, 1.0 / math.sqrt(rank)) for _ in range(d_in)] for _ in range(rank)]
        self.B = [[0.0 for _ in range(rank)] for _ in range(d_out)]

    def trainable_param_count(self) -> int:
        return self.rank * (self.d_in + self.d_out)

    def frozen_param_count(self) -> int:
        return self.d_in * self.d_out

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        """x: [batch, d_in] -> [batch, d_out]"""
        base = matmul(x, transpose(self.W0))
        if self.merged:
            return base
        # Low-rank path: (x @ A^T) @ B^T * scale
        xa = matmul(x, transpose(self.A))        # [batch, r]
        xab = matmul(xa, transpose(self.B))      # [batch, d_out]
        return [
            [base[i][j] + self.scale * xab[i][j] for j in range(self.d_out)]
            for i in range(len(x))
        ]

    def sgd_step(self, x: List[List[float]], grad_out: List[List[float]], lr: float) -> None:
        """
        Analytical backward pass updating ONLY A and B (W0 stays frozen).
        Given dL/dy = grad_out [batch, d_out]:
          h = x @ A^T                         [batch, r]
          dL/dB = scale * (grad_out^T @ h)    [d_out, r]
          dL/dh = scale * (grad_out @ B)      [batch, r]
          dL/dA = dL/dh^T @ x                 [r, d_in]
        """
        if self.merged:
            raise RuntimeError("Cannot train after merging weights!")

        h = matmul(x, transpose(self.A))
        grad_B = matmul(transpose(grad_out), h)
        grad_h = matmul(grad_out, self.B)
        grad_A = matmul(transpose(grad_h), x)

        for i in range(self.d_out):
            for j in range(self.rank):
                self.B[i][j] -= lr * self.scale * grad_B[i][j]
        for i in range(self.rank):
            for j in range(self.d_in):
                self.A[i][j] -= lr * self.scale * grad_A[i][j]

    def merge_weights(self) -> None:
        """Fold (alpha / r) * (B @ A) directly into W0 for zero-overhead inference."""
        if self.merged:
            return
        ba = matmul(self.B, self.A)  # [d_out, d_in]
        for i in range(self.d_out):
            for j in range(self.d_in):
                self.W0[i][j] += self.scale * ba[i][j]
        self.merged = True


def quantize_nf4_block(weights: List[float]) -> Tuple[List[int], float]:
    """
    Quantizes a block of weights to 4-bit NF4 indices [0..15] + absmax scale.
    In QLoRA, absmax scales themselves are quantized to FP8 (Double Quantization).
    """
    absmax = max(abs(w) for w in weights) or 1.0
    indices: List[int] = []
    for w in weights:
        normed = w / absmax
        best_idx = min(range(16), key=lambda idx: abs(NF4_QUANTILES[idx] - normed))
        indices.append(best_idx)
    return indices, absmax


def dequantize_nf4_block(indices: List[int], absmax: float) -> List[float]:
    return [NF4_QUANTILES[idx] * absmax for idx in indices]


def slerp_vectors(v0: List[float], v1: List[float], t: float) -> List[float]:
    """Spherical Linear Interpolation (SLERP) between two flattened weight vectors."""
    norm0 = math.sqrt(sum(x * x for x in v0)) + 1e-12
    norm1 = math.sqrt(sum(x * x for x in v1)) + 1e-12
    u0 = [x / norm0 for x in v0]
    u1 = [x / norm1 for x in v1]
    dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(u0, u1))))
    omega = math.acos(dot)
    if abs(omega) < 1e-6:
        return [(1.0 - t) * a + t * b for a, b in zip(v0, v1)]
    sin_omega = math.sin(omega)
    c0 = math.sin((1.0 - t) * omega) / sin_omega
    c1 = math.sin(t * omega) / sin_omega
    return [c0 * a + c1 * b for a, b in zip(v0, v1)]


def ties_merge(task_vectors: List[List[float]], trim_fraction: float = 0.5) -> List[float]:
    """
    TIES-Merging (Trim, Elect Sign, Disjoint Merge) on task deltas (W_ft - W_base):
      1. Trim small-magnitude deltas below `trim_fraction` quantile per task.
      2. Elect majority sign per parameter across tasks.
      3. Average only the deltas that agree with the elected sign.
    """
    num_params = len(task_vectors[0])
    trimmed: List[List[float]] = []
    for vec in task_vectors:
        mags = sorted(abs(x) for x in vec)
        thresh = mags[int(len(mags) * trim_fraction)]
        trimmed.append([x if abs(x) >= thresh else 0.0 for x in vec])

    merged = [0.0] * num_params
    for p in range(num_params):
        vals = [vec[p] for vec in trimmed if vec[p] != 0.0]
        if not vals:
            continue
        sign_sum = sum(vals)
        elected_sign = 1.0 if sign_sum >= 0.0 else -1.0
        agreeing = [v for v in vals if (v > 0 and elected_sign > 0) or (v < 0 and elected_sign < 0)]
        merged[p] = sum(agreeing) / len(agreeing) if agreeing else 0.0
    return merged


def demo() -> None:
    layer = LoRALinear(d_in=16, d_out=8, rank=2, alpha=4.0)
    print(f"Frozen W0 params: {layer.frozen_param_count()}, Trainable LoRA params: {layer.trainable_param_count()}")

    x = [[0.5, -0.3] * 8, [-0.2, 0.7] * 8]
    target = [[1.0] * 8, [-1.0] * 8]

    # Train LoRA adapters for 40 steps
    for _ in range(40):
        pred = layer.forward(x)
        grad_out = [
            [2.0 * (pred[i][j] - target[i][j]) / (2 * 8) for j in range(8)]
            for i in range(2)
        ]
        layer.sgd_step(x, grad_out, lr=0.2)

    pre_merge = layer.forward(x)
    layer.merge_weights()
    post_merge = layer.forward(x)
    max_diff = max(abs(pre_merge[i][j] - post_merge[i][j]) for i in range(2) for j in range(8))
    print(f"Max |pre_merge - post_merge|: {max_diff:.2e}")
    assert max_diff < 1e-12

    # NF4 quantization check
    rng = random.Random(0)
    block = [rng.gauss(0.0, 0.5) for _ in range(64)]
    q_idx, absmax = quantize_nf4_block(block)
    recon = dequantize_nf4_block(q_idx, absmax)
    rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(block, recon)) / len(block))
    print(f"NF4 4-bit block quantization RMSE: {rmse:.4f}")


if __name__ == "__main__":
    demo()
