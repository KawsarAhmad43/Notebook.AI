"""Ex 14.1.1: Implement exact Shapley values and expose the permutation trap.

Complete the 4 TODO functions below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Callable, List, Sequence, Tuple


def marginal_contribution(
    value_fn: Callable[[Tuple[int, ...]], float],
    subset: Tuple[int, ...],
    feature_idx: int,
) -> float:
    """Return v(S union {feature_idx}) - v(S) where S is sorted tuple."""
    # TODO: Construct the sorted tuple containing subset + (feature_idx,)
    # Hint: tuple(sorted(subset + (feature_idx,)))
    raise NotImplementedError


def exact_shapley_values(
    value_fn: Callable[[Tuple[int, ...]], float],
    num_features: int,
) -> List[float]:
    """Compute exact Shapley values phi_0, ..., phi_{M-1} over all 2^M coalitions."""
    # TODO:
    # 1. Precompute M! using math.factorial(num_features).
    # 2. For each feature i in range(num_features):
    #    - Let others = [j for j in range(num_features) if j != i]
    #    - For s_size in range(num_features):
    #        weight = |S|! * (M - |S| - 1)! / M!
    #        For each subset in itertools.combinations(others, s_size):
    #            phi_i += weight * marginal_contribution(value_fn, subset, i)
    raise NotImplementedError


def permutation_importance_drop(
    model_fn: Callable[[Sequence[float]], float],
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    seed: int = 123,
) -> List[float]:
    """Return validation MSE increase when each feature column is shuffled."""
    # TODO:
    # 1. Compute base_mse = mean((model_fn(row) - target)**2) over (X, y).
    # 2. For each column j:
    #    - Copy column j values, shuffle with random.Random(seed).shuffle(...)
    #    - Build perturbed rows perm_X with column j replaced
    #    - Append (perm_mse - base_mse) to result list.
    raise NotImplementedError


def detect_pdp_ice_cancellation(
    model_fn: Callable[[Sequence[float]], float],
    X: Sequence[Sequence[float]],
    feature_idx: int,
    grid: Sequence[float],
) -> Tuple[float, float]:
    """Return (max_abs_pdp_change, mean_abs_ice_change) across the grid.

    If max_abs_pdp_change is near 0 while mean_abs_ice_change is large,
    opposite subgroup trends are cancelling out in the PDP.
    """
    # TODO:
    # 1. For each row in X, compute ICE curve [model_fn(row with feature_idx=g) for g in grid].
    # 2. Compute PDP curve by averaging ICE curves across rows at each grid point.
    # 3. max_abs_pdp_change = max(pdp) - min(pdp)
    # 4. mean_abs_ice_change = mean(max(curve) - min(curve) for curve in ice_curves)
    raise NotImplementedError
