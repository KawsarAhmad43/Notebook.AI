"""
Pure-Python Walk-Forward Time-Series Forecaster, Pinball Loss & EWMA Anomaly Detector
======================================================================================
Demonstrates:
1. Strict walk-forward TimeSeriesSplit (zero future leakage).
2. Strictly causal lag & rolling-window feature engineering.
3. Seasonal Naive baseline vs Global Quantile Forecaster (P10 / P50 / P90)
   trained with Pinball Loss.
4. EWMA (Exponentially Weighted Moving Average) anomaly detection.

Runs with Python 3.12 standard library only.
"""

import math
import random
from typing import Dict, List, Sequence, Tuple


def pinball_loss(y_true: float, y_pred: float, q: float) -> float:
    """
    Pinball (quantile) loss for quantile q in (0, 1):
        L_q(y, y_hat) = max(q * (y - y_hat), (q - 1) * (y - y_hat))
    """
    err = y_true - y_pred
    return max(q * err, (q - 1.0) * err)


def mean_pinball_loss(
    y_trues: Sequence[float], y_preds: Sequence[float], q: float
) -> float:
    return sum(pinball_loss(y, yh, q) for y, yh in zip(y_trues, y_preds)) / len(y_trues)


def generate_synthetic_demand(
    n_days: int = 180, seed: int = 42
) -> Tuple[List[float], List[int]]:
    """
    Generates daily demand with upward trend, weekly seasonality (period=7),
    noise, and 3 injected spike anomalies. Returns (series, true_anomaly_indices).
    """
    rng = random.Random(seed)
    weekly_pattern = [10.0, 12.0, 11.5, 13.0, 16.0, 22.0, 19.0]  # Mon..Sun
    series: List[float] = []
    for t in range(n_days):
        trend = 0.05 * t
        seasonal = weekly_pattern[t % 7]
        noise = rng.gauss(0.0, 1.2)
        series.append(max(0.1, 20.0 + trend + seasonal + noise))

    anomalies = [75, 120, 155]
    for idx in anomalies:
        if idx < n_days:
            series[idx] += 25.0
    return series, anomalies


def walk_forward_splits(
    n_samples: int, min_train_size: int, horizon: int, step: int
) -> List[Tuple[range, range]]:
    """
    Expanding-window walk-forward CV splits.
    Train indices: [0, train_end)
    Test indices:  [train_end, train_end + horizon)
    """
    splits: List[Tuple[range, range]] = []
    train_end = min_train_size
    while train_end + horizon <= n_samples:
        splits.append((range(0, train_end), range(train_end, train_end + horizon)))
        train_end += step
    return splits


def build_causal_features(series: Sequence[float], t: int) -> List[float]:
    """
    Builds strictly causal features for predicting y[t] using ONLY y[0..t-1]:
    - bias = 1.0
    - lag_1 = y[t-1]
    - lag_7 = y[t-7]
    - rolling_mean_7 = mean(y[t-7 : t])
    - rolling_std_7 = std(y[t-7 : t])
    - sin_dow, cos_dow = sin/cos of (t % 7)
    """
    lag_1 = series[t - 1]
    lag_7 = series[t - 7]
    window = series[t - 7 : t]
    mean_7 = sum(window) / 7.0
    var_7 = sum((x - mean_7) ** 2 for x in window) / 7.0
    std_7 = math.sqrt(var_7)
    angle = 2.0 * math.pi * (t % 7) / 7.0
    return [1.0, lag_1, lag_7, mean_7, std_7, math.sin(angle), math.cos(angle)]


class QuantileLinearForecaster:
    """
    Direct linear quantile regressor trained via subgradient descent on Pinball Loss.
    Uses feature standardization fitted strictly on training rows.
    """

    def __init__(self, n_features: int, q: float):
        self.q = q
        self.weights = [0.0] * n_features
        self.means = [0.0] * n_features
        self.stds = [1.0] * n_features

    def _fit_scaler(self, X: List[List[float]]) -> None:
        n = len(X)
        d = len(X[0])
        for j in range(1, d):  # skip bias at index 0
            col = [row[j] for row in X]
            m = sum(col) / n
            s = math.sqrt(sum((v - m) ** 2 for v in col) / n)
            self.means[j] = m
            self.stds[j] = s if s > 1e-8 else 1.0

    def _transform_row(self, row: List[float]) -> List[float]:
        out = [row[0]]
        for j in range(1, len(row)):
            out.append((row[j] - self.means[j]) / self.stds[j])
        return out

    def fit(
        self,
        X: List[List[float]],
        y: List[float],
        epochs: int = 120,
        lr: float = 0.05,
        l2: float = 1e-3,
    ) -> None:
        self._fit_scaler(X)
        Xs = [self._transform_row(r) for r in X]
        self.weights = [0.0] * len(Xs[0])
        # Initialize bias to training median/mean
        self.weights[0] = sum(y) / len(y)

        for _ in range(epochs):
            for row, target in zip(Xs, y):
                pred = sum(w * x for w, x in zip(self.weights, row))
                err = target - pred
                # Subgradient of Pinball Loss w.r.t. pred is -q if err > 0 else (1 - q)
                grad_pred = -self.q if err > 0.0 else (1.0 - self.q)
                for j in range(len(self.weights)):
                    reg = l2 * self.weights[j] if j > 0 else 0.0
                    self.weights[j] -= lr * (grad_pred * row[j] + reg)

    def predict(self, row: List[float]) -> float:
        r = self._transform_row(row)
        return sum(w * x for w, x in zip(self.weights, r))


def ewma_anomaly_detector(
    series: Sequence[float], alpha: float = 0.2, z_thresh: float = 3.0, warmup: int = 14
) -> List[int]:
    """
    Online EWMA anomaly detector:
    Maintains exponentially weighted mean `mu` and variance `var`.
    Flags index t if |y[t] - mu| / sqrt(var) > z_thresh after warmup.
    Updates statistics cleanly (skipping extreme spikes from corrupting baseline).
    """
    mu = series[0]
    var = 1.0
    flagged: List[int] = []
    for t in range(1, len(series)):
        sigma = math.sqrt(max(var, 1e-6))
        z = abs(series[t] - mu) / sigma
        if t >= warmup and z > z_thresh:
            flagged.append(t)
            continue  # do not let anomaly pollute running baseline
        diff = series[t] - mu
        mu = alpha * series[t] + (1.0 - alpha) * mu
        var = (1.0 - alpha) * (var + alpha * diff * diff)
    return flagged


def main() -> None:
    series, true_anomalies = generate_synthetic_demand(n_days=180, seed=42)
    splits = walk_forward_splits(
        n_samples=len(series), min_train_size=90, horizon=7, step=7
    )

    naive_mae_all: List[float] = []
    model_p50_mae_all: List[float] = []
    pinball_losses: Dict[float, List[float]] = {0.1: [], 0.5: [], 0.9: []}

    for train_rng, test_rng in splits:
        # Build causal training matrix starting at t=7 (need 7-day history)
        X_train = [build_causal_features(series, t) for t in range(7, train_rng.stop)]
        y_train = [series[t] for t in range(7, train_rng.stop)]

        models = {q: QuantileLinearForecaster(len(X_train[0]), q) for q in (0.1, 0.5, 0.9)}
        for m in models.values():
            m.fit(X_train, y_train, epochs=80, lr=0.04)

        # Direct/1-step rolling evaluation over the test horizon
        for t in test_rng:
            feats = build_causal_features(series, t)
            y_true = series[t]
            naive_pred = series[t - 7]
            naive_mae_all.append(abs(y_true - naive_pred))

            preds = {q: m.predict(feats) for q, m in models.items()}
            model_p50_mae_all.append(abs(y_true - preds[0.5]))
            for q in (0.1, 0.5, 0.9):
                pinball_losses[q].append(pinball_loss(y_true, preds[q], q))

    print("=== Walk-Forward CV Results (12 folds x 7 days) ===")
    print(f"Seasonal Naive MAE : {sum(naive_mae_all)/len(naive_mae_all):.3f}")
    print(f"Quantile P50 MAE   : {sum(model_p50_mae_all)/len(model_p50_mae_all):.3f}")
    for q in (0.1, 0.5, 0.9):
        avg_pb = sum(pinball_losses[q]) / len(pinball_losses[q])
        print(f"Pinball Loss (q={q:.1f}): {avg_pb:.3f}")

    detected = ewma_anomaly_detector(series, alpha=0.2, z_thresh=3.5, warmup=14)
    print(f"\nInjected anomalies: {true_anomalies}")
    print(f"EWMA detected     : {detected}")


if __name__ == "__main__":
    main()
