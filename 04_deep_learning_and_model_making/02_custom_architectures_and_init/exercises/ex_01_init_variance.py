"""
Exercise 04.2.1 — Signal Variance Across 30 Layers (N(0,1) vs Kaiming Init)

Your task:
1. Implement `kaiming_std(fan_in)` for ReLU layers.
2. Implement `xavier_std(fan_in, fan_out)` for linear/tanh layers.
3. Implement `residual_branch_scale(num_layers)` for 1/sqrt(2L) residual scaling.
4. Implement `measure_30_layer_second_moment(init_std, width, num_layers, seed)`
   to propagate a unit-variance vector through 30 ReLU linear layers.

Run verification with:
    python 04_deep_learning_and_model_making/02_custom_architectures_and_init/exercises/verify_ex_01.py
"""

from __future__ import annotations
import math
import random
from typing import List


def kaiming_std(fan_in: int) -> float:
    """Return Kaiming/He normal standard deviation for ReLU: sqrt(2 / fan_in)."""
    # TODO 1: Return sqrt(2.0 / fan_in)
    raise NotImplementedError("Complete TODO 1 in kaiming_std")


def xavier_std(fan_in: int, fan_out: int) -> float:
    """Return Xavier/Glorot normal standard deviation: sqrt(2 / (fan_in + fan_out))."""
    # TODO 2: Return sqrt(2.0 / (fan_in + fan_out))
    raise NotImplementedError("Complete TODO 2 in xavier_std")


def residual_branch_scale(num_layers: int) -> float:
    """Return 1 / sqrt(2 * num_layers) scaling factor for residual output projections."""
    # TODO 3: Return 1.0 / math.sqrt(2.0 * num_layers)
    raise NotImplementedError("Complete TODO 3 in residual_branch_scale")


def measure_30_layer_second_moment(
    init_std: float,
    width: int = 128,
    num_layers: int = 30,
    seed: int = 42,
) -> float:
    """
    Propagate a random N(0, 1) vector of length `width` through `num_layers`
    ReLU linear layers, each with weights drawn from N(0, init_std^2).
    Return the final layer's mean squared activation (second moment), or float('inf')
    if values overflow.
    """
    # TODO 4:
    # 1. Initialize x = [rng.gauss(0.0, 1.0) for _ in range(width)] using rng = random.Random(seed)
    # 2. For each of `num_layers` layers, compute width output neurons:
    #    y_j = max(0.0, sum(xi * rng.gauss(0.0, init_std) for xi in x))
    # 3. Guard against overflow (if any v > 1e100 or math.isinf(v), return float("inf"))
    # 4. Return sum(v * v for v in x) / width
    raise NotImplementedError("Complete TODO 4 in measure_30_layer_second_moment")
