"""
Automated verification for Exercise 17.03.1 (Conformal Prediction & UQ).
Run: python verify_ex_01.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import ex_01_conformal_uq as ex


def test_conformal_quantile() -> None:
    scores = [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3, 3.1]  # n = 9
    # ceil((9 + 1) * 0.9) = 9 -> 9th element = 3.1
    q = ex.conformal_quantile(scores, alpha=0.10)
    assert math.isclose(q, 3.1), f"Expected 3.1, got {q}"

    # Too few samples for alpha=0.01 -> ceil(10 * 0.99) = 10 > 9 -> inf
    q_inf = ex.conformal_quantile(scores, alpha=0.01)
    assert math.isinf(q_inf), f"Expected inf for small n, got {q_inf}"
    print("[PASS] test_conformal_quantile")


def test_split_conformal_regressor_coverage() -> None:
    rng = random.Random(2026)

    def sample_errors(n: int) -> tuple:
        y_true = [rng.uniform(-10, 10) for _ in range(n)]
        # Skewed, non-Gaussian noise
        y_pred = [
            yt - (rng.gauss(0, 1.0) if rng.random() < 0.8 else rng.uniform(-5, 5))
            for yt in y_true
        ]
        return y_true, y_pred

    cal_y, cal_pred = sample_errors(600)
    test_y, test_pred = sample_errors(1500)

    alpha = 0.10
    reg = ex.SplitConformalRegressor(alpha=alpha)
    reg.calibrate(cal_y, cal_pred)
    intervals = reg.predict_intervals(test_pred)

    coverage = sum(1 for (lo, hi), yt in zip(intervals, test_y) if lo <= yt <= hi) / len(test_y)
    assert coverage >= 1.0 - alpha - 0.02, f"Coverage too low: {coverage:.3f}"
    print(f"[PASS] test_split_conformal_regressor_coverage (coverage={coverage:.2%})")


def test_split_conformal_classifier_aps() -> None:
    rng = random.Random(99)

    def make_probs(n: int) -> tuple:
        probs_list, ys = [], []
        for _ in range(n):
            yt = rng.randrange(4)
            logits = [rng.gauss(0, 0.8) for _ in range(4)]
            logits[yt] += rng.uniform(0.7, 2.2)
            m = max(logits)
            exps = [math.exp(v - m) for v in logits]
            s = sum(exps)
            probs_list.append([e / s for e in exps])
            ys.append(yt)
        return probs_list, ys

    cal_probs, cal_y = make_probs(600)
    test_probs, test_y = make_probs(1500)

    alpha = 0.10
    clf = ex.SplitConformalClassifier(alpha=alpha)
    clf.calibrate_aps(cal_probs, cal_y)
    sets = clf.predict_sets_aps(test_probs)

    coverage = sum(1 for s, yt in zip(sets, test_y) if yt in s) / len(test_y)
    assert coverage >= 1.0 - alpha - 0.02, f"APS coverage too low: {coverage:.3f}"
    assert all(len(s) >= 1 for s in sets), "Prediction sets should be non-empty"
    print(f"[PASS] test_split_conformal_classifier_aps (coverage={coverage:.2%})")


def test_ensemble_uncertainty() -> None:
    mean, std = ex.ensemble_uncertainty([10.0, 12.0, 14.0])
    assert math.isclose(mean, 12.0), f"Expected mean 12.0, got {mean}"
    expected_std = math.sqrt(((10 - 12) ** 2 + 0 + (14 - 12) ** 2) / 3)
    assert math.isclose(std, expected_std, rel_tol=1e-6), f"Expected {expected_std}, got {std}"
    print("[PASS] test_ensemble_uncertainty")


if __name__ == "__main__":
    test_conformal_quantile()
    test_split_conformal_regressor_coverage()
    test_split_conformal_classifier_aps()
    test_ensemble_uncertainty()
    print("\nAll 17.03 verification tests passed!")
