"""
From-scratch BatchNorm1d, LayerNorm, RMSNorm, InvertedDropout, and Label Smoothing
in pure Python (zero external dependencies).
"""

from __future__ import annotations
import math
import random
from typing import List


Matrix = List[List[float]]


class BatchNorm1d:
    """Normalizes across the batch axis (axis=0) for each feature column."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.running_mean = [0.0] * num_features
        self.running_var = [1.0] * num_features
        self.training = True

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False

    def __call__(self, x: Matrix) -> Matrix:
        B = len(x)
        D = self.num_features
        if self.training:
            assert B > 1, "BatchNorm1d in train() mode requires batch_size > 1!"
            mean = [sum(x[b][d] for b in range(B)) / B for d in range(D)]
            var = [sum((x[b][d] - mean[d]) ** 2 for b in range(B)) / B for d in range(D)]
            for d in range(D):
                self.running_mean[d] = (1.0 - self.momentum) * self.running_mean[d] + self.momentum * mean[d]
                self.running_var[d] = (1.0 - self.momentum) * self.running_var[d] + self.momentum * var[d]
        else:
            mean = self.running_mean
            var = self.running_var

        out: Matrix = []
        for b in range(B):
            row = [
                self.gamma[d] * ((x[b][d] - mean[d]) / math.sqrt(var[d] + self.eps)) + self.beta[d]
                for d in range(D)
            ]
            out.append(row)
        return out


class LayerNorm:
    """Normalizes across the feature axis (axis=-1) independently per row/token."""

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        self.D = normalized_shape
        self.eps = eps
        self.gamma = [1.0] * self.D
        self.beta = [0.0] * self.D

    def __call__(self, x: Matrix) -> Matrix:
        out: Matrix = []
        for row in x:
            mean = sum(row) / self.D
            var = sum((v - mean) ** 2 for v in row) / self.D
            inv_std = 1.0 / math.sqrt(var + self.eps)
            out.append([self.gamma[d] * (row[d] - mean) * inv_std + self.beta[d] for d in range(self.D)])
        return out


class RMSNorm:
    """Root Mean Square Layer Normalization: no mean subtraction, no beta shift."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6) -> None:
        self.D = normalized_shape
        self.eps = eps
        self.gamma = [1.0] * self.D

    def __call__(self, x: Matrix) -> Matrix:
        out: Matrix = []
        for row in x:
            ms = sum(v * v for v in row) / self.D
            inv_rms = 1.0 / math.sqrt(ms + self.eps)
            out.append([self.gamma[d] * row[d] * inv_rms for d in range(self.D)])
        return out


class InvertedDropout:
    """Scales kept activations by 1/(1-p) during training; identity at eval."""

    def __init__(self, p: float = 0.2, seed: int = 42) -> None:
        assert 0.0 <= p < 1.0
        self.p = p
        self.training = True
        self.rng = random.Random(seed)

    def __call__(self, x: Matrix) -> Matrix:
        if not self.training or self.p == 0.0:
            return x
        scale = 1.0 / (1.0 - self.p)
        return [
            [v * scale if self.rng.random() >= self.p else 0.0 for v in row]
            for row in x
        ]


def label_smoothed_cross_entropy(logits: List[float], target_idx: int, smoothing: float = 0.1) -> float:
    K = len(logits)
    max_l = max(logits)
    exps = [math.exp(l - max_l) for l in logits]
    sum_exps = sum(exps)
    log_probs = [(l - max_l) - math.log(sum_exps) for l in logits]

    loss = 0.0
    for k in range(K):
        target_prob = (1.0 - smoothing) if k == target_idx else 0.0
        target_prob += smoothing / K
        loss -= target_prob * log_probs[k]
    return loss


def demo() -> None:
    x = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    bn = BatchNorm1d(4)
    ln = LayerNorm(4)
    rms = RMSNorm(4)

    print("BatchNorm1d(train):", [[round(v, 3) for v in r] for r in bn(x)])
    bn.eval()
    print("BatchNorm1d(eval, B=1):", [[round(v, 3) for v in r] for r in bn([x[0]])])
    print("LayerNorm:", [[round(v, 3) for v in r] for r in ln(x)])
    print("RMSNorm  :", [[round(v, 3) for v in r] for r in rms(x)])
    print("Label-smoothed CE (smoothing=0.1):", round(label_smoothed_cross_entropy([2.0, 0.5, -1.0], 0, 0.1), 4))


if __name__ == "__main__":
    demo()
