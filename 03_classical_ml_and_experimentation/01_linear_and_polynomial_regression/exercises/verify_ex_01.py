"""Verification suite for Exercise 03.1.1 (Ridge & Lasso from scratch)."""

import math
import random
from ex_01_ridge_lasso_scratch import (
    LassoCoordinateDescent,
    RidgeRegression,
    StandardScaler,
    soft_threshold,
)


def test_standard_scaler():
    X = [[10.0, 100.0], [20.0, 200.0], [30.0, 300.0]]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    for j in range(2):
        col = [row[j] for row in Xs]
        mean = sum(col) / len(col)
        var = sum((v - mean) ** 2 for v in col) / len(col)
        assert abs(mean) < 1e-9, f"Expected mean 0, got {mean}"
        assert abs(math.sqrt(var) - 1.0) < 1e-9, f"Expected std 1, got {math.sqrt(var)}"
    print("[PASS] StandardScaler zero-mean & unit-variance")


def test_soft_threshold():
    assert abs(soft_threshold(2.5, 1.0) - 1.5) < 1e-9
    assert abs(soft_threshold(-2.5, 1.0) - (-1.5)) < 1e-9
    assert soft_threshold(0.8, 1.0) == 0.0
    assert soft_threshold(-0.99, 1.0) == 0.0
    print("[PASS] soft_threshold operator")


def test_ridge_shrinkage():
    random.seed(7)
    X = [[random.gauss(0, 1), random.gauss(0, 1)] for _ in range(120)]
    y = [3.0 * r[0] - 2.0 * r[1] + 1.0 + random.gauss(0, 0.1) for r in X]
    Xs = StandardScaler().fit_transform(X)

    low_reg = RidgeRegression(alpha=0.001, lr=0.1, epochs=500).fit(Xs, y)
    high_reg = RidgeRegression(alpha=2.0, lr=0.1, epochs=500).fit(Xs, y)

    norm_low = sum(w * w for w in low_reg.weights)
    norm_high = sum(w * w for w in high_reg.weights)
    assert norm_high < norm_low, "Higher Ridge alpha must shrink weight L2 norm"
    assert abs(low_reg.weights[0] - 3.0) < 0.35
    print("[PASS] RidgeRegression weight shrinkage")


def test_lasso_sparsity():
    random.seed(123)
    # Features 0 and 1 carry signal; features 2, 3, 4, 5 are pure noise
    X = [[random.gauss(0, 1) for _ in range(6)] for _ in range(180)]
    y = [4.0 * r[0] - 3.0 * r[1] + random.gauss(0, 0.25) for r in X]
    Xs = StandardScaler().fit_transform(X)

    lasso = LassoCoordinateDescent(alpha=0.4, max_iter=600).fit(Xs, y)
    assert abs(lasso.weights[0]) > 2.5, f"Expected strong weight[0], got {lasso.weights[0]}"
    assert abs(lasso.weights[1]) > 1.5, f"Expected strong weight[1], got {lasso.weights[1]}"
    noise_weights = lasso.weights[2:]
    zeroed = sum(1 for w in noise_weights if abs(w) < 1e-6)
    assert zeroed >= 3, f"Expected Lasso to zero out noisy features, got {noise_weights}"
    print(f"[PASS] LassoCoordinateDescent zeroed {zeroed}/4 noisy features")


if __name__ == "__main__":
    test_standard_scaler()
    test_soft_threshold()
    test_ridge_shrinkage()
    test_lasso_sparsity()
    print("\nAll 03.01 tests passed!")
