"""
Exercise 04.3.1 — Implement AdamW & Cosine Warmup from Scratch

Your task:
1. Complete `StudentAdamW.step(params, grads)` using decoupled weight decay,
   1st/2nd moment EMAs, and bias correction.
2. Complete `student_cosine_warmup_lr(step, total_steps, warmup_steps, max_lr, min_lr)`.

Run verification with:
    python 04_deep_learning_and_model_making/03_optimizers_and_lr_schedules/exercises/verify_ex_01.py
"""

from __future__ import annotations
import math
from typing import List, Tuple


class StudentAdamW:
    def __init__(
        self,
        num_params: int,
        lr: float = 1e-2,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
    ) -> None:
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m: List[float] = [0.0] * num_params
        self.v: List[float] = [0.0] * num_params

    def step(self, params: List[float], grads: List[float]) -> None:
        """
        Perform one AdamW update in-place on `params`.
        Hints:
        1. Increment self.t by 1.
        2. For each index i:
           - Decoupled weight decay: params[i] -= lr * weight_decay * params[i]
           - m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
           - v[i] = beta2 * v[i] + (1 - beta2) * (grads[i] ** 2)
           - m_hat = m[i] / (1 - beta1 ** t)
           - v_hat = v[i] / (1 - beta2 ** t)
           - params[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)
        """
        # TODO 1: Implement AdamW step
        raise NotImplementedError("Complete TODO 1 in StudentAdamW.step")


def student_cosine_warmup_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
) -> float:
    """
    Linear warmup from 0 -> max_lr over `warmup_steps`, then cosine decay to `min_lr`.
    Hints:
    - During warmup (step < warmup_steps): return max_lr * (step + 1) / warmup_steps
    - After warmup: progress = (step - warmup_steps) / (total_steps - warmup_steps)
      return min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))
    """
    # TODO 2: Implement linear warmup + cosine decay
    raise NotImplementedError("Complete TODO 2 in student_cosine_warmup_lr")
