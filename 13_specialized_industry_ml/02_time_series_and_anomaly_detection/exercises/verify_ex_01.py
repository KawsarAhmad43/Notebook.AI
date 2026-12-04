"""Verification suite for Exercise 13.02 (Time-Series & Anomaly Detection)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_walkforward_quantile as ex


def test_pinball_loss() -> None:
    # Under-prediction at P90 -> 0.9 * (10 - 8) = 1.8
    assert math.isclose(ex.pinball_loss(10.0, 8.0, 0.9), 1.8, rel_tol=1e-6)
    # Over-prediction at P90 -> (0.9 - 1) * (10 - 12) = 0.2
    assert math.isclose(ex.pinball_loss(10.0, 12.0, 0.9), 0.2, rel_tol=1e-6)
    # At q=0.5, pinball loss equals 0.5 * |y - y_hat|
    assert math.isclose(ex.pinball_loss(10.0, 7.0, 0.5), 1.5, rel_tol=1e-6)


def test_walk_forward_splits() -> None:
    splits = ex.walk_forward_splits(n_samples=20, min_train_size=10, horizon=4, step=3)
    assert len(splits) == 3
    assert splits[0] == (range(0, 10), range(10, 14))
    assert splits[1] == (range(0, 13), range(13, 17))
    assert splits[2] == (range(0, 16), range(16, 20))


def test_causal_features_no_leakage() -> None:
    s1 = [10.0, 12.0, 14.0, 16.0, 18.0, 999.0, 999.0]
    s2 = [10.0, 12.0, 14.0, 16.0, 18.0, -500.0, 1234.0]
    f1 = ex.build_causal_lag_features(s1, t=5, lags=[1, 3], window=4)
    f2 = ex.build_causal_lag_features(s2, t=5, lags=[1, 3], window=4)
    # Changing series[5:] must NOT affect features for t=5!
    assert f1 == f2, "Future leakage detected!"
    # Expected: lag_1=18, lag_3=14, mean([12,14,16,18])=15, std=sqrt(5)
    assert math.isclose(f1[0], 18.0, rel_tol=1e-6)
    assert math.isclose(f1[1], 14.0, rel_tol=1e-6)
    assert math.isclose(f1[2], 15.0, rel_tol=1e-6)
    assert math.isclose(f1[3], math.sqrt(5.0), rel_tol=1e-6)


def test_seasonal_naive() -> None:
    series = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    preds = ex.seasonal_naive_forecast(series, train_end=6, horizon=5, period=3)
    # last_cycle = [4.0, 5.0, 6.0] -> wraps to [4.0, 5.0, 6.0, 4.0, 5.0]
    assert preds == [4.0, 5.0, 6.0, 4.0, 5.0]


def test_ewma_anomaly_flags() -> None:
    series = [10.0] * 25
    series[18] = 50.0
    flags = ex.ewma_anomaly_flags(series, alpha=0.2, z_thresh=3.5, warmup=10)
    assert flags == [18], f"Expected [18], got {flags}"


if __name__ == "__main__":
    tests = [
        test_pinball_loss,
        test_walk_forward_splits,
        test_causal_features_no_leakage,
        test_seasonal_naive,
        test_ewma_anomaly_flags,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("\nAll 13.02 verification tests passed!")
