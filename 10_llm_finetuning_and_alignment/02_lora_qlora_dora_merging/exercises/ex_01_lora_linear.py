"""
Exercise 10.2.1: Implement LoRALinear From Scratch & Verify Merge Parity
-------------------------------------------------------------------------
Your task:
Complete `StudentLoRALinear` below:
1. `__init__`: Initialize `W0` [d_out, d_in] (frozen), `A` [r, d_in] (~ N(0, 1/sqrt(r))),
   and `B` [d_out, r] (all zeros).
2. `forward(x)`: Return `x @ W0^T + (alpha / r) * (x @ A^T @ B^T)` when unmerged,
   or `x @ W0^T` when `self.merged == True`.
3. `sgd_step(x, grad_out, lr)`: Update ONLY `A` and `B` using analytical gradients
   (do NOT modify `W0`).
4. `merge()`: Fold `(alpha / r) * (B @ A)` into `W0` and set `self.merged = True`.

Run `python exercises/verify_ex_01.py` to test:
- Parameter count matches `r * (d_in + d_out)`.
- At initialization (step 0), LoRA delta is exactly zero (`B = 0`).
- Training reduces MSE loss while `W0` stays untouched.
- Post-merge outputs match pre-merge outputs within `< 1e-6`.
"""

from __future__ import annotations

import math
import os
import random
import sys
from typing import List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from implementations.lora_from_scratch import matmul, transpose  # noqa: E402


class StudentLoRALinear:
    def __init__(
        self,
        d_in: int,
        d_out: int,
        rank: int = 4,
        alpha: float = 8.0,
        seed: int = 42,
    ) -> None:
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.merged = False

        rng = random.Random(seed)
        self.W0: List[List[float]] = [
            [rng.gauss(0.0, 0.2) for _ in range(d_in)] for _ in range(d_out)
        ]

        # TODO 1: Initialize self.A [rank, d_in] with Gauss(0, 1/sqrt(rank))
        # and self.B [d_out, rank] with all zeros (0.0).
        self.A: List[List[float]] = []
        self.B: List[List[float]] = []
        raise NotImplementedError("TODO 1: Initialize A and B")

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        """
        x has shape [batch, d_in]. Returns shape [batch, d_out].
        Hint: `base = matmul(x, transpose(self.W0))`
        If `self.merged` is True, return `base` directly.
        Otherwise add `self.scale * ((x @ A^T) @ B^T)`.
        """
        # TODO 2: Implement forward pass
        raise NotImplementedError("TODO 2: Implement forward")

    def sgd_step(self, x: List[List[float]], grad_out: List[List[float]], lr: float) -> None:
        """
        Update ONLY self.A and self.B. Never touch self.W0 here!
        Formulas:
          h = x @ A^T                         # [batch, rank]
          grad_B = grad_out^T @ h             # [d_out, rank]
          grad_h = grad_out @ B               # [batch, rank]
          grad_A = grad_h^T @ x               # [rank, d_in]
        Update:
          B -= lr * scale * grad_B
          A -= lr * scale * grad_A
        """
        # TODO 3: Implement analytical SGD update for A and B
        raise NotImplementedError("TODO 3: Implement sgd_step")

    def merge(self) -> None:
        """
        Fold `(alpha / r) * (B @ A)` into `self.W0` and set `self.merged = True`.
        """
        # TODO 4: Implement weight merging
        raise NotImplementedError("TODO 4: Implement merge")
