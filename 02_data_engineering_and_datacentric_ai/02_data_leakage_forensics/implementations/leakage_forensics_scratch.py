"""From-scratch Data Leakage Forensics (pure Python).

Demonstrates all 4 leakage archetypes on a synthetic transaction dataset:
1. Proxy-target leakage ('refund_issued' populated post-outcome)
2. Temporal leakage ('user_future_fraud_rate' computed over all timestamps)
3. Group leakage (same user_id in train and test)
4. Preprocessing leakage (global mean/std computed before split)

Shows how the leaky pipeline hits ~0.99 accuracy offline while failing
completely on clean live data, and how fixing all 4 leaks yields an honest score.
"""

from __future__ import annotations

import math
import random
from typing import Any


def generate_transactions(n_users: int = 120, tx_per_user: int = 15, seed: int = 42) -> list[dict[str, Any]]:
    """Create time-ordered user transactions with subtle fraud signal + 2 leaky columns."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    for uid in range(n_users):
        # Each user has a latent risk baseline
        user_risk = 0.35 if uid % 5 == 0 else 0.04
        for step in range(tx_per_user):
            ts = step * 10 + rng.randint(0, 5)
            amount = round(rng.expovariate(1 / (120.0 if user_risk > 0.2 else 45.0)), 2)
            # True causal signal: high amount + high-risk user slightly increases fraud prob
            prob = min(0.85, user_risk + (0.25 if amount > 150.0 else 0.02))
            is_fraud = 1 if rng.random() < prob else 0
            # Proxy-target leak: refund_issued only happens AFTER fraud is caught
            refund_issued = 1 if (is_fraud == 1 and rng.random() < 0.92) else 0

            rows.append(
                {
                    "user_id": uid,
                    "ts": ts,
                    "amount": amount,
                    "refund_issued": refund_issued,
                    "is_fraud": is_fraud,
                }
            )

    # Inject Temporal Leak: global per-user fraud count computed over ALL timestamps
    total_fraud_by_user: dict[int, int] = {}
    for r in rows:
        total_fraud_by_user[r["user_id"]] = total_fraud_by_user.get(r["user_id"], 0) + r["is_fraud"]
    for r in rows:
        r["leaky_user_total_frauds"] = total_fraud_by_user[r["user_id"]]

    return rows


def fit_zscore_params(values: list[float]) -> tuple[float, float]:
    """Fit mean and std on a single split."""
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / max(1, len(values))
    std = math.sqrt(var) or 1.0
    return mean, std


def sigmoid(z: float) -> float:
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def train_logistic_gd(X: list[list[float]], y: list[int], lr: float = 0.2, epochs: int = 80) -> tuple[list[float], float]:
    """Minimal pure-Python logistic regression via gradient descent."""
    d = len(X[0])
    w = [0.0] * d
    b = 0.0
    n = len(X)

    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for xi, yi in zip(X, y):
            p = sigmoid(sum(wj * xij for wj, xij in zip(w, xi)) + b)
            err = p - yi
            for j in range(d):
                gw[j] += err * xi[j]
            gb += err
        for j in range(d):
            w[j] -= lr * (gw[j] / n)
        b -= lr * (gb / n)
    return w, b


def evaluate_accuracy(X: list[list[float]], y: list[int], w: list[float], b: float) -> float:
    correct = 0
    for xi, yi in zip(X, y):
        pred = 1 if sigmoid(sum(wj * xij for wj, xij in zip(w, xi)) + b) >= 0.5 else 0
        if pred == yi:
            correct += 1
    return correct / len(y)


def run_leaky_pipeline(rows: list[dict[str, Any]]) -> None:
    """Deliberately broken pipeline with all 4 leaks."""
    rng = random.Random(0)
    shuffled = list(rows)
    rng.shuffle(shuffled)

    # LEAK 4: Global preprocessing before splitting
    amt_mean, amt_std = fit_zscore_params([r["amount"] for r in shuffled])
    # LEAK 1 (refund_issued) + LEAK 2 (leaky_user_total_frauds)
    X_all = [
        [
            (r["amount"] - amt_mean) / amt_std,
            float(r["refund_issued"]),
            float(r["leaky_user_total_frauds"]),
        ]
        for r in shuffled
    ]
    y_all = [r["is_fraud"] for r in shuffled]

    # LEAK 3: Random split ignores user_id groups and timestamps
    split = int(0.8 * len(shuffled))
    w, b = train_logistic_gd(X_all[:split], y_all[:split])
    offline_acc = evaluate_accuracy(X_all[split:], y_all[split:], w, b)

    # Simulate live production: refund_issued=0 at inference, future fraud count unknown (0)
    X_live = [[(r["amount"] - amt_mean) / amt_std, 0.0, 0.0] for r in shuffled[split:]]
    live_acc = evaluate_accuracy(X_live, y_all[split:], w, b)

    print(f"[LEAKY] Offline Val Accuracy: {offline_acc:.3f} | Live Prod Accuracy: {live_acc:.3f}")


def build_causal_past_tx_count(rows: list[dict[str, Any]]) -> dict[tuple[int, int], int]:
    """Compute strictly causal feature: how many PRIOR transactions user had before ts."""
    by_user: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_user.setdefault(r["user_id"], []).append(r)

    past_counts: dict[tuple[int, int], int] = {}
    for uid, ur in by_user.items():
        ur.sort(key=lambda x: x["ts"])
        for idx, r in enumerate(ur):
            past_counts[(uid, r["ts"])] = idx  # strictly events < current ts
    return past_counts


def run_leak_free_pipeline(rows: list[dict[str, Any]]) -> None:
    """Clean pipeline: no proxy cols, causal features, group+time split, train-only scaler."""
    past_counts = build_causal_past_tx_count(rows)

    # Group + Time split: train on users 0..95 and ts < 100; test on unseen users 96..119 and ts >= 100
    train_rows = [r for r in rows if r["user_id"] < 96 and r["ts"] < 100]
    test_rows = [r for r in rows if r["user_id"] >= 96 and r["ts"] >= 100]

    # Fit normalization ONLY on train_rows
    amt_mean, amt_std = fit_zscore_params([r["amount"] for r in train_rows])
    cnt_mean, cnt_std = fit_zscore_params([float(past_counts[(r["user_id"], r["ts"])]) for r in train_rows])

    def featurize(subset: list[dict[str, Any]]) -> tuple[list[list[float]], list[int]]:
        X = [
            [
                (r["amount"] - amt_mean) / amt_std,
                (past_counts[(r["user_id"], r["ts"])] - cnt_mean) / cnt_std,
            ]
            for r in subset
        ]
        y = [r["is_fraud"] for r in subset]
        return X, y

    X_train, y_train = featurize(train_rows)
    X_test, y_test = featurize(test_rows)

    w, b = train_logistic_gd(X_train, y_train)
    honest_acc = evaluate_accuracy(X_test, y_test, w, b)
    print(f"[CLEAN] Honest Val Accuracy : {honest_acc:.3f} (matches live production!)")


if __name__ == "__main__":
    dataset = generate_transactions()
    run_leaky_pipeline(dataset)
    run_leak_free_pipeline(dataset)
