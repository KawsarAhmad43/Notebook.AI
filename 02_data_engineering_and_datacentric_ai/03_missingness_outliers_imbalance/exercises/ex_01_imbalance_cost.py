"""Exercise 02.3.1: Robust Scaling, MNAR Indicator, PR-AUC & Cost-Optimal Threshold.

Run verification:
    python verify_ex_01.py
"""

from __future__ import annotations

import math


def fit_transform_robust_mnar(
    train_vals: list[float],
    test_vals: list[float],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Fit median & IQR on non-NaN `train_vals`, then transform train & test.

    TODO 1:
        - Compute `median` and `iqr = q75 - q25` from non-NaN values in `train_vals`.
          (If `iqr == 0.0`, fall back to `1.0`. Use linear interpolation for quantiles.)
        - For each value `v` in a list:
            - If `math.isnan(v)`: return `(0.0, 1.0)` (imputed to median -> 0.0 scaled, flag=1.0).
            - Otherwise: return `((v - median) / iqr, 0.0)`.
        - Return `(train_transformed, test_transformed)`.

    Hint:
        Sort non-NaN `train_vals` first. For quantile `q` in `[0, 1]`,
        `pos = q * (n - 1)`, interpolate between `floor(pos)` and `ceil(pos)`.
    """
    raise NotImplementedError("Complete TODO 1 in fit_transform_robust_mnar")


def compute_pr_auc(y_true: list[int], y_scores: list[float]) -> float:
    """Compute exact area under the Precision-Recall curve.

    TODO 2:
        - Sort `(y_scores, y_true)` by `y_scores` descending.
        - Walk down the sorted list, tracking cumulative `tp` and `fp`.
        - At each step, `recall = tp / total_positives`, `precision = tp / (tp + fp)`.
        - Accumulate `precision * (recall - prev_recall)`.
        - Return 0.0 if `total_positives == 0`.
    """
    raise NotImplementedError("Complete TODO 2 in compute_pr_auc")


def optimal_threshold(cost_fp: float, cost_fn: float) -> float:
    """Return the Bayes-optimal decision threshold p* = C_FP / (C_FP + C_FN).

    TODO 3:
        Implement the exact closed-form threshold formula.
    """
    raise NotImplementedError("Complete TODO 3 in optimal_threshold")
