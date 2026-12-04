"""
Exercise 13.02: Walk-Forward Forecasting, Pinball Loss & EWMA Anomaly Detection
===============================================================================
Complete the 5 TODO functions below using pure Python.
Run `python verify_ex_01.py` from this folder to check your work.
"""

import math
from typing import List, Sequence, Tuple


def pinball_loss(y_true: float, y_pred: float, q: float) -> float:
    """
    Compute Pinball (quantile) loss for quantile q in (0, 1):
        L_q(y, y_hat) = max(q * (y - y_hat), (q - 1) * (y - y_hat))

    Example:
      y_true = 10.0, y_pred = 8.0, q = 0.9 -> err = 2.0
      max(0.9 * 2.0, -0.1 * 2.0) = 1.8 (heavy penalty for under-predicting P90!)
    """
    # TODO: Implement pinball_loss
    raise NotImplementedError


def walk_forward_splits(
    n_samples: int, min_train_size: int, horizon: int, step: int
) -> List[Tuple[range, range]]:
    """
    Generate expanding-window walk-forward CV splits.
    Each split is `(train_range, test_range)` where:
      - `train_range` is `range(0, train_end)`
      - `test_range` is `range(train_end, train_end + horizon)`
      - Start with `train_end = min_train_size` and increment by `step`
        while `train_end + horizon <= n_samples`.
    """
    # TODO: Implement walk_forward_splits
    raise NotImplementedError


def build_causal_lag_features(
    series: Sequence[float], t: int, lags: Sequence[int], window: int
) -> List[float]:
    """
    Build strictly causal features for target index `t` using ONLY `series[:t]`:
      1. For each lag `l` in `lags`, append `series[t - l]`.
      2. Compute `rolling_mean` over `series[t - window : t]`.
      3. Compute `rolling_std` (population std) over `series[t - window : t]`.
      4. Return `[lag_1, ..., lag_k, rolling_mean, rolling_std]`.

    CRITICAL: Never read `series[t]` or any index > t!
    """
    # TODO: Implement build_causal_lag_features
    raise NotImplementedError


def seasonal_naive_forecast(
    series: Sequence[float], train_end: int, horizon: int, period: int
) -> List[float]:
    """
    Predict `horizon` future steps starting at `train_end` using Seasonal Naive:
      For h in 0..horizon-1, predict `series[train_end + h - period]`.
    (If `horizon > period`, wrap back into the last known cycle before `train_end`.)

    Hint:
      last_cycle = series[train_end - period : train_end]
      Then step h uses `last_cycle[h % period]`.
    """
    # TODO: Implement seasonal_naive_forecast
    raise NotImplementedError


def ewma_anomaly_flags(
    series: Sequence[float], alpha: float = 0.2, z_thresh: float = 3.0, warmup: int = 10
) -> List[int]:
    """
    Online EWMA anomaly detector:
      1. Initialize `mu = series[0]`, `var = 1.0`.
      2. For t from 1 to len(series) - 1:
           sigma = math.sqrt(max(var, 1e-6))
           z = abs(series[t] - mu) / sigma
           If t >= warmup and z > z_thresh:
               append t to `flagged` and `continue` (skip updating baseline!)
           diff = series[t] - mu
           mu = alpha * series[t] + (1.0 - alpha) * mu
           var = (1.0 - alpha) * (var + alpha * diff * diff)
      3. Return `flagged`.
    """
    # TODO: Implement ewma_anomaly_flags
    raise NotImplementedError
