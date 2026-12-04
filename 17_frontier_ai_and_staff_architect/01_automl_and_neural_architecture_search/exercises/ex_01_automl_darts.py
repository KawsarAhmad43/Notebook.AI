"""Exercise 17.01 — OOF AutoML Stacking & DARTS Continuous Relaxation.

Complete the three functions below, then run:
  python 17_frontier_ai_and_staff_architect/01_automl_and_neural_architecture_search/exercises/verify_ex_01.py
"""

from __future__ import annotations

import math
from typing import Callable


def softmax(logits: list[float]) -> list[float]:
    """Numerically stable softmax over a 1D list of floats.

    Hint:
      1. m = max(logits)
      2. exps = [math.exp(z - m) for z in logits]
      3. s = sum(exps); return [e / s for e in exps]
    """
    raise NotImplementedError("Implement softmax")


def darts_mixed_op(x: float, alphas: list[float], ops: list[Callable[[float], float]]) -> float:
    """Compute DARTS weighted mixture: sum_k softmax(alphas)[k] * ops[k](x)."""
    raise NotImplementedError("Implement darts_mixed_op")


def build_oof_predictions(
    n_samples: int,
    n_folds: int,
    fit_and_predict: Callable[[list[int], list[int]], list[float]],
) -> list[float]:
    """Generate strict Out-of-Fold predictions covering indices 0..n_samples-1.

    Hint:
      1. Split indices [0, ..., n_samples - 1] into `n_folds` contiguous folds.
      2. For each fold `val_idx`, `train_idx` is all other indices.
      3. Call `preds = fit_and_predict(train_idx, val_idx)` which returns one prediction per `val_idx`.
      4. Place each prediction into `oof[idx]` at the matching validation index.
    """
    raise NotImplementedError("Implement build_oof_predictions")
