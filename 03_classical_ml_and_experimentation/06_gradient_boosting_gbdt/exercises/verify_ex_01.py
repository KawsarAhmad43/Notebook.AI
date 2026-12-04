"""
Verification suite for Exercise 03.6.1 (ex_01_gbdt.py).
Run:
    python exercises/verify_ex_01.py
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import ex_01_gbdt as ex


def test_leaf_weight():
    w = ex.compute_optimal_leaf_weight(G=-4.0, H=3.0, reg_lambda=1.0)
    assert math.isclose(w, 1.0, rel_tol=1e-6), f"Expected 1.0, got {w}"
    w2 = ex.compute_optimal_leaf_weight(G=6.0, H=2.0, reg_lambda=4.0)
    assert math.isclose(w2, -1.0, rel_tol=1e-6), f"Expected -1.0, got {w2}"
    print("[PASS] compute_optimal_leaf_weight")


def test_split_gain():
    # G_L=-4, H_L=2, G_R=4, H_R=2, lam=0, gamma=0.5 -> 0.5*(16/2 + 16/2 - 0) - 0.5 = 7.5
    gain = ex.compute_split_gain(-4.0, 2.0, 4.0, 2.0, reg_lambda=0.0, gamma=0.5)
    assert math.isclose(gain, 7.5, rel_tol=1e-6), f"Expected 7.5, got {gain}"
    print("[PASS] compute_split_gain")


def test_logloss_grad_hess():
    g, h = ex.compute_logloss_grad_hess([1, 0], [0.0, 0.0])
    assert math.isclose(g[0], -0.5, rel_tol=1e-6) and math.isclose(g[1], 0.5, rel_tol=1e-6)
    assert math.isclose(h[0], 0.25, rel_tol=1e-6) and math.isclose(h[1], 0.25, rel_tol=1e-6)
    print("[PASS] compute_logloss_grad_hess")


def test_stump_gbdt():
    rng = random.Random(123)
    X, y = [], []
    for _ in range(120):
        x1 = rng.uniform(-2.0, 2.0)
        x2 = rng.uniform(-2.0, 2.0)
        X.append([x1, x2])
        y.append(2.0 * x1 - 1.5 * x2)

    train_hist, val_hist = ex.train_and_evaluate_stump_gbdt(
        X[:90], y[:90], X[90:], y[90:], n_rounds=25, lr=0.2, reg_lambda=1.0
    )
    assert len(train_hist) == 25 and len(val_hist) == 25
    assert train_hist[-1] < train_hist[0] * 0.35, f"Train loss did not drop enough: {train_hist[0]} -> {train_hist[-1]}"
    assert val_hist[-1] < val_hist[0] * 0.40, f"Val loss did not drop enough: {val_hist[0]} -> {val_hist[-1]}"
    print(f"[PASS] train_and_evaluate_stump_gbdt (Val MSE: {val_hist[0]:.3f} -> {val_hist[-1]:.3f})")


if __name__ == "__main__":
    test_leaf_weight()
    test_split_gain()
    test_logloss_grad_hess()
    test_stump_gbdt()
    print("\nAll 03.06 verification checks passed!")
