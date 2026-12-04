"""
17.03 - Uncertainty Quantification & Conformal Prediction (Pure Python)

Implements from scratch:
1. DeepEnsembleRegressor: M bootstrapped regressors measuring epistemic uncertainty.
2. SplitConformalRegressor: Distribution-free prediction intervals with >= (1 - alpha) coverage.
3. SplitConformalClassifier: Adaptive Prediction Sets (APS) for multi-class classification.
4. Demonstration of the training-set calibration trap vs held-out calibration.
"""

import math
import random
from typing import List, Tuple


def conformal_quantile(scores: List[float], alpha: float) -> float:
    """Compute the finite-sample conformal quantile: ceil((n + 1) * (1 - alpha)) / n."""
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")

    sorted_scores = sorted(scores)
    # 1-indexed rank k = ceil((n + 1) * (1 - alpha))
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        # Not enough calibration samples to guarantee (1 - alpha) finitely
        return float("inf")
    return sorted_scores[k - 1]


class SimpleLinearRegressor:
    """1D Ordinary Least Squares regressor: y_hat = slope * x + intercept."""

    def __init__(self) -> None:
        self.slope: float = 0.0
        self.intercept: float = 0.0

    def fit(self, xs: List[float], ys: List[float]) -> None:
        n = len(xs)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        den = sum((x - mean_x) ** 2 for x in xs)
        self.slope = num / den if den > 1e-12 else 0.0
        self.intercept = mean_y - self.slope * mean_x

    def predict(self, x: float) -> float:
        return self.slope * x + self.intercept


class DeepEnsembleRegressor:
    """Ensemble of M bootstrapped regressors to estimate mean and epistemic std."""

    def __init__(self, num_models: int = 10, seed: int = 42) -> None:
        self.num_models = num_models
        self.rng = random.Random(seed)
        self.models: List[SimpleLinearRegressor] = []

    def fit(self, xs: List[float], ys: List[float]) -> None:
        n = len(xs)
        self.models = []
        for _ in range(self.num_models):
            # Bootstrap sample with replacement
            indices = [self.rng.randrange(n) for _ in range(n)]
            bx = [xs[i] for i in indices]
            by = [ys[i] for i in indices]
            model = SimpleLinearRegressor()
            model.fit(bx, by)
            self.models.append(model)

    def predict_with_uncertainty(self, x: float) -> Tuple[float, float]:
        preds = [m.predict(x) for m in self.models]
        mean_pred = sum(preds) / len(preds)
        var = sum((p - mean_pred) ** 2 for p in preds) / len(preds)
        return mean_pred, math.sqrt(var)


class SplitConformalRegressor:
    """Wraps any point predictor to produce intervals [y_hat - q, y_hat + q]."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_hat: float = 0.0

    def calibrate(self, y_true: List[float], y_pred: List[float]) -> float:
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length.")
        scores = [abs(yt - yp) for yt, yp in zip(y_true, y_pred)]
        self.q_hat = conformal_quantile(scores, self.alpha)
        return self.q_hat

    def predict_intervals(self, y_pred: List[float]) -> List[Tuple[float, float]]:
        return [(yp - self.q_hat, yp + self.q_hat) for yp in y_pred]


class SplitConformalClassifier:
    """Adaptive Prediction Sets (APS) conformal wrapper for classification."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_hat: float = 1.0

    @staticmethod
    def _aps_score(probs: List[float], true_class: int) -> float:
        # Sort classes by descending probability and accumulate until true_class
        ranked = sorted(enumerate(probs), key=lambda item: item[1], reverse=True)
        cum_prob = 0.0
        for cls_idx, p in ranked:
            cum_prob += p
            if cls_idx == true_class:
                return cum_prob
        return 1.0

    def calibrate(self, probs_list: List[List[float]], y_true: List[int]) -> float:
        scores = [self._aps_score(probs, yt) for probs, yt in zip(probs_list, y_true)]
        self.q_hat = conformal_quantile(scores, self.alpha)
        return self.q_hat

    def predict_sets(self, probs_list: List[List[float]]) -> List[List[int]]:
        pred_sets: List[List[int]] = []
        for probs in probs_list:
            ranked = sorted(enumerate(probs), key=lambda item: item[1], reverse=True)
            chosen: List[int] = []
            cum_prob = 0.0
            for cls_idx, p in ranked:
                chosen.append(cls_idx)
                cum_prob += p
                if cum_prob >= self.q_hat:
                    break
            pred_sets.append(chosen)
        return pred_sets


def _generate_regression_data(
    n: int, rng: random.Random, x_low: float = -3.0, x_high: float = 3.0
) -> Tuple[List[float], List[float]]:
    xs, ys = [], []
    for _ in range(n):
        x = rng.uniform(x_low, x_high)
        # Non-Gaussian heavy-tailed noise (mixture of small and occasional large noise)
        noise = rng.gauss(0.0, 0.8) if rng.random() < 0.85 else rng.gauss(0.0, 3.5)
        y = 2.5 * x - 1.0 + noise
        xs.append(x)
        ys.append(y)
    return xs, ys


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def main() -> None:
    rng = random.Random(123)

    # 1. Regression: Deep Ensemble + Split Conformal
    x_train, y_train = _generate_regression_data(300, rng)
    x_cal, y_cal = _generate_regression_data(500, rng)
    x_test, y_test = _generate_regression_data(1000, rng)

    ensemble = DeepEnsembleRegressor(num_models=15, seed=7)
    ensemble.fit(x_train, y_train)

    # Check epistemic uncertainty in-distribution vs out-of-distribution
    _, std_in = ensemble.predict_with_uncertainty(0.5)
    _, std_ood = ensemble.predict_with_uncertainty(15.0)
    print(f"[Deep Ensemble] Epistemic std at x=0.5 (in-dist): {std_in:.4f}")
    print(f"[Deep Ensemble] Epistemic std at x=15.0 (OOD):    {std_ood:.4f}")

    # Split Conformal calibration on held-out calibration split
    cal_preds = [ensemble.predict_with_uncertainty(x)[0] for x in x_cal]
    test_preds = [ensemble.predict_with_uncertainty(x)[0] for x in x_test]

    alpha = 0.10
    cp_reg = SplitConformalRegressor(alpha=alpha)
    q_hat = cp_reg.calibrate(y_cal, cal_preds)
    intervals = cp_reg.predict_intervals(test_preds)

    covered = sum(1 for (lo, hi), yt in zip(intervals, y_test) if lo <= yt <= hi)
    avg_width = sum(hi - lo for lo, hi in intervals) / len(intervals)
    print(
        f"[Split Conformal Regression] Target: {1 - alpha:.0%} | "
        f"Empirical Coverage: {covered / len(y_test):.2%} | "
        f"q_hat: {q_hat:.3f} | Avg Width: {avg_width:.3f}"
    )

    # 2. Classification: Adaptive Prediction Sets (APS)
    def sample_clf_batch(n: int) -> Tuple[List[List[float]], List[int]]:
        probs_batch, labels = [], []
        for _ in range(n):
            true_c = rng.randrange(4)
            logits = [rng.gauss(0.0, 0.7) for _ in range(4)]
            logits[true_c] += rng.uniform(0.8, 2.5)
            probs_batch.append(_softmax(logits))
            labels.append(true_c)
        return probs_batch, labels

    cal_probs, cal_y = sample_clf_batch(500)
    test_probs, test_y = sample_clf_batch(1000)

    cp_clf = SplitConformalClassifier(alpha=alpha)
    q_clf = cp_clf.calibrate(cal_probs, cal_y)
    pred_sets = cp_clf.predict_sets(test_probs)

    clf_cov = sum(1 for s, yt in zip(pred_sets, test_y) if yt in s) / len(test_y)
    avg_set_size = sum(len(s) for s in pred_sets) / len(pred_sets)
    print(
        f"[Split Conformal APS]        Target: {1 - alpha:.0%} | "
        f"Empirical Coverage: {clf_cov:.2%} | "
        f"q_hat: {q_clf:.3f} | Avg Set Size: {avg_set_size:.2f}"
    )

    # 3. Trap demonstration: Overfit model calibrated on its own training set
    memorized_preds = [y + rng.uniform(-0.05, 0.05) for y in y_train]
    broken_cp = SplitConformalRegressor(alpha=alpha)
    broken_q = broken_cp.calibrate(y_train, memorized_preds)
    broken_intervals = broken_cp.predict_intervals(test_preds)
    broken_cov = sum(
        1 for (lo, hi), yt in zip(broken_intervals, y_test) if lo <= yt <= hi
    ) / len(y_test)
    print(
        f"[TRAP: Train Calibration]    Target: {1 - alpha:.0%} | "
        f"Broken Coverage: {broken_cov:.2%} (q_hat={broken_q:.3f})"
    )


if __name__ == "__main__":
    main()
