"""From-scratch MNAR Missingness, Robust Scaling, PR-AUC & Cost-Optimal Thresholding.

Demonstrates on a 1:200 imbalanced fraud dataset:
1. Median imputation + binary MNAR missingness indicator (fit on train only).
2. Robust scaling (median / IQR) vs StandardScaler under heavy-tailed outliers.
3. Exact Precision-Recall AUC (PR-AUC) vs misleading accuracy.
4. Bayes-optimal decision threshold p* = C_FP / (C_FP + C_FN) vs naive 0.50.
"""

from __future__ import annotations

import math
import random


def quantile_sorted(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile on an already-sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def fit_robust_imputer(values: list[float]) -> tuple[float, float]:
    """Fit median and IQR on non-NaN training values."""
    valid = sorted(v for v in values if not math.isnan(v))
    if not valid:
        return 0.0, 1.0
    med = quantile_sorted(valid, 0.50)
    q25 = quantile_sorted(valid, 0.25)
    q75 = quantile_sorted(valid, 0.75)
    iqr = (q75 - q25) or 1.0
    return med, iqr


def transform_robust_with_indicator(values: list[float], median: float, iqr: float) -> list[tuple[float, float]]:
    """Return [(robust_scaled_value, is_missing_flag), ...]."""
    out: list[tuple[float, float]] = []
    for v in values:
        if math.isnan(v):
            out.append((0.0, 1.0))  # (median - median)/iqr == 0.0, flag == 1.0
        else:
            out.append(((v - median) / iqr, 0.0))
    return out


def compute_pr_auc(y_true: list[int], y_scores: list[float]) -> float:
    """Compute exact area under the Precision-Recall curve."""
    total_pos = sum(y_true)
    if total_pos == 0:
        return 0.0

    paired = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    pr_auc = 0.0

    for _, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / total_pos
        precision = tp / (tp + fp)
        pr_auc += precision * (recall - prev_recall)
        prev_recall = recall
    return pr_auc


def bayes_optimal_threshold(cost_fp: float, cost_fn: float) -> float:
    """Compute Bayes-optimal probability cutoff p* = C_FP / (C_FP + C_FN)."""
    return cost_fp / (cost_fp + cost_fn)


def evaluate_business_cost(
    y_true: list[int],
    y_probs: list[float],
    threshold: float,
    cost_fp: float,
    cost_fn: float,
) -> dict[str, float]:
    """Compute accuracy, recall, precision, and total business cost at threshold."""
    tp = fp = fn = tn = 0
    for yt, yp in zip(y_true, y_probs):
        pred = 1 if yp >= threshold else 0
        if pred == 1 and yt == 1:
            tp += 1
        elif pred == 1 and yt == 0:
            fp += 1
        elif pred == 0 and yt == 1:
            fn += 1
        else:
            tn += 1

    total_cost = fp * cost_fp + fn * cost_fn
    acc = (tp + tn) / len(y_true)
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "threshold": threshold,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "total_cost": total_cost,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def main() -> None:
    rng = random.Random(42)
    n = 20_000
    # 1:200 positive rate (~0.5% fraud)
    y_true = [1 if rng.random() < 0.005 else 0 for _ in range(n)]

    # Simulate MNAR + heavy-tailed feature:
    # Fraudsters often leave amount missing (MNAR) or have larger amounts, plus 1% outliers
    raw_amounts: list[float] = []
    for yt in y_true:
        if yt == 1 and rng.random() < 0.45:
            raw_amounts.append(float("nan"))  # MNAR signal!
        elif rng.random() < 0.01:
            raw_amounts.append(50_000.0)  # heavy-tail outlier
        else:
            base = 180.0 if yt == 1 else 35.0
            raw_amounts.append(round(rng.expovariate(1 / base), 2))

    # Split 70/30
    split = int(0.7 * n)
    med, iqr = fit_robust_imputer(raw_amounts[:split])
    test_feats = transform_robust_with_indicator(raw_amounts[split:], med, iqr)
    y_test = y_true[split:]

    # Calibrated probability proxy combining robust amount + missingness indicator
    def sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    y_probs = [sigmoid(-5.8 + 0.6 * min(x_scaled, 6.0) + 3.2 * is_miss) for x_scaled, is_miss in test_feats]

    pr_auc = compute_pr_auc(y_test, y_probs)
    print(f"Test Set Size: {len(y_test):,} | Positives: {sum(y_test)} ({sum(y_test)/len(y_test):.2%})")
    print(f"PR-AUC: {pr_auc:.4f}")

    cost_fp, cost_fn = 5.0, 200.0
    p_star = bayes_optimal_threshold(cost_fp, cost_fn)

    naive_res = evaluate_business_cost(y_test, y_probs, threshold=0.50, cost_fp=cost_fp, cost_fn=cost_fn)
    opt_res = evaluate_business_cost(y_test, y_probs, threshold=p_star, cost_fp=cost_fp, cost_fn=cost_fn)

    print(f"\n[Naive threshold=0.50]   acc={naive_res['accuracy']:.4f}, recall={naive_res['recall']:.2%}, cost=${naive_res['total_cost']:,.0f}")
    print(f"[Bayes p*={p_star:.4f}]       acc={opt_res['accuracy']:.4f}, recall={opt_res['recall']:.2%}, cost=${opt_res['total_cost']:,.0f}")


if __name__ == "__main__":
    main()
