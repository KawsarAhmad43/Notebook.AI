"""
From-scratch AdamW optimizer, Global Gradient Norm Clipping, and LR Schedules
(Linear Warmup + Cosine Decay, and WSD Warmup-Stable-Decay) in pure Python.
"""

from __future__ import annotations
import math
from typing import Dict, List


class PureAdamW:
    """From-scratch AdamW matching PyTorch's torch.optim.AdamW numerics."""

    def __init__(
        self,
        num_params: int,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.m: List[float] = [0.0] * num_params
        self.v: List[float] = [0.0] * num_params

    def step(self, params: List[float], grads: List[float]) -> None:
        assert len(params) == len(grads) == len(self.m)
        self.step_count += 1
        t = self.step_count
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - (b1 ** t)
        bc2 = 1.0 - (b2 ** t)

        for i in range(len(params)):
            g = grads[i]
            # 1. Decoupled weight decay applied directly to parameter
            params[i] -= self.lr * self.weight_decay * params[i]

            # 2. Update biased 1st and 2nd moment estimates
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)

            # 3. Bias-corrected moments and adaptive parameter update
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


def clip_grad_norm_(grads: List[float], max_norm: float) -> float:
    """Global L2 gradient norm clipping. Returns the original norm."""
    total_norm = math.sqrt(sum(g * g for g in grads))
    if total_norm > max_norm and total_norm > 0.0:
        scale = max_norm / total_norm
        for i in range(len(grads)):
            grads[i] *= scale
    return total_norm


def cosine_warmup_lr(
    step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float = 0.0
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def wsd_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
) -> float:
    """Warmup-Stable-Decay (WSD) schedule used in modern LLM pretraining."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    decay_start = total_steps - decay_steps
    if step < decay_start:
        return max_lr
    progress = min(1.0, (step - decay_start) / max(1, decay_steps))
    return max_lr - (max_lr - min_lr) * progress


def demo() -> None:
    # Minimize f(w0, w1) = 50 * w0^2 + 0.5 * (w1 - 3)^2 (a classic ravine!)
    w = [4.0, -2.0]
    opt = PureAdamW(num_params=2, lr=0.1, weight_decay=0.01)

    for step in range(50):
        grads = [100.0 * w[0], 1.0 * (w[1] - 3.0)]
        clip_grad_norm_(grads, max_norm=10.0)
        opt.lr = cosine_warmup_lr(step, total_steps=50, warmup_steps=5, max_lr=0.2, min_lr=0.01)
        opt.step(w, grads)
        if step in (0, 24, 49):
            loss = 50.0 * w[0] ** 2 + 0.5 * (w[1] - 3.0) ** 2
            print(f"step={step:2d} | lr={opt.lr:.4f} | w=[{w[0]:.4f}, {w[1]:.4f}] | loss={loss:.5f}")


if __name__ == "__main__":
    demo()
