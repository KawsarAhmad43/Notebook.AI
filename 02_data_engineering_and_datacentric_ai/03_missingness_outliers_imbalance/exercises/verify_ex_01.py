"""Verification script for Exercise 02.3.1."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ex_01_imbalance_cost import compute_pr_auc, fit_transform_robust_mnar, optimal_threshold


def test_imbalance_and_robust() -> None:
    # Train: [10, 11, 12, 13, 10000, NaN] -> non-NaN sorted: [10, 11, 12, 13, 10000]
    # median = 12.0, q25 = 11.0, q75 = 13.0 -> iqr = 2.0
    train_vals = [10.0, 11.0, 12.0, 13.0, 10000.0, float("nan")]
    test_vals = [14.0, float("nan")]

    tr_out, te_out = fit_transform_robust_mnar(train_vals, test_vals)
    assert tr_out[0] == (-1.0, 0.0), f"Expected (-1.0, 0.0), got {tr_out[0]}"
    assert tr_out[2] == (0.0, 0.0), f"Expected (0.0, 0.0), got {tr_out[2]}"
    assert tr_out[-1] == (0.0, 1.0), f"Expected MNAR flag (0.0, 1.0), got {tr_out[-1]}"
    assert te_out[0] == (1.0, 0.0), f"Expected (1.0, 0.0) for test 14.0, got {te_out[0]}"
    assert te_out[1] == (0.0, 1.0), f"Expected (0.0, 1.0) for test NaN, got {te_out[1]}"

    # Perfect ranking -> PR-AUC = 1.0
    assert abs(compute_pr_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) - 1.0) < 1e-9
    # Imperfect ranking: [1, 0, 1, 0] -> recalls: 0.5 (prec 1.0), 0.5 (prec 0.5), 1.0 (prec 2/3)
    # area = 1.0*0.5 + (2/3)*0.5 = 5/6
    auc = compute_pr_auc([1, 0, 1, 0], [0.9, 0.7, 0.6, 0.1])
    assert abs(auc - (5.0 / 6.0)) < 1e-9, f"Expected 0.8333, got {auc}"

    p_star = optimal_threshold(cost_fp=5.0, cost_fn=195.0)
    assert abs(p_star - 0.025) < 1e-9, f"Expected 0.025, got {p_star}"

    print("PASS: All 02.03 robust scaling, PR-AUC, and Bayes threshold checks passed!")


if __name__ == "__main__":
    test_imbalance_and_robust()
