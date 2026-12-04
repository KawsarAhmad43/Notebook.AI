"""
Verification suite for Exercise 03.10.1 (ex_01_experimentation.py).
Run:
    python exercises/verify_ex_01.py
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import ex_01_experimentation as ex


def test_ece():
    # Perfectly calibrated bin: 2 samples at 0.5, one 1 and one 0 -> ECE = 0.0
    ece0 = ex.compute_ece([1, 0], [0.5, 0.5], n_bins=5)
    assert math.isclose(ece0, 0.0, abs_tol=1e-6), f"Expected 0.0, got {ece0}"

    # Overconfident: predicts 0.95 for 2 samples that are both 0 -> |0 - 0.95| = 0.95
    ece1 = ex.compute_ece([0, 0], [0.95, 0.95], n_bins=10)
    assert math.isclose(ece1, 0.95, abs_tol=1e-6), f"Expected 0.95, got {ece1}"
    print("[PASS] compute_ece")


def test_platt_scaler():
    rng = random.Random(42)
    logits = [rng.gauss(0.0, 2.0) for _ in range(300)]
    y = [1 if rng.random() < ex.sigmoid(0.4 * z - 0.5) else 0 for z in logits]

    raw_probs = [ex.sigmoid(z) for z in logits]
    ece_before = ex.compute_ece(y, raw_probs, n_bins=10)

    a, b = ex.fit_platt_scaler(logits, y, lr=0.2, epochs=500)
    cal_probs = [ex.sigmoid(a * z + b) for z in logits]
    ece_after = ex.compute_ece(y, cal_probs, n_bins=10)

    assert ece_after < ece_before * 0.5, f"Platt scaling did not reduce ECE enough: {ece_before:.4f} -> {ece_after:.4f}"
    print(f"[PASS] fit_platt_scaler (ECE: {ece_before:.4f} -> {ece_after:.4f})")


def test_bandits():
    ucb_reg, ts_reg = ex.compare_bandits([0.05, 0.10, 0.25, 0.08], n_rounds=10000, seed=42)
    # Random guessing regret would be ~1300; good bandits should be well under 300
    assert 0.0 < ucb_reg < 350.0, f"UCB1 regret too high: {ucb_reg}"
    assert 0.0 < ts_reg < 250.0, f"Thompson Sampling regret too high: {ts_reg}"
    print(f"[PASS] compare_bandits 10k rounds (UCB1={ucb_reg:.1f}, TS={ts_reg:.1f})")


if __name__ == "__main__":
    test_ece()
    test_platt_scaler()
    test_bandits()
    print("\nAll 03.10 verification checks passed!")
