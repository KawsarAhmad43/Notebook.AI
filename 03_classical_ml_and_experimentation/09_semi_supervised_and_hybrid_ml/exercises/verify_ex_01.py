"""
Verification suite for Exercise 03.9.1 (ex_01_semi_supervised.py).
Run:
    python exercises/verify_ex_01.py
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import ex_01_semi_supervised as ex


def test_transition_matrix():
    X = [[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]]
    T = ex.build_rbf_transition_matrix(X, gamma=1.0)
    assert len(T) == 3 and len(T[0]) == 3
    for row in T:
        assert math.isclose(sum(row), 1.0, rel_tol=1e-6), "Each row of T must sum to 1.0"
    assert T[0][1] > T[0][2], "Closer neighbor must have higher transition probability"
    print("[PASS] build_rbf_transition_matrix")


def test_label_propagation_moons():
    rng = random.Random(42)
    X, y_true = [], []
    for i in range(60):
        t = math.pi * i / 59.0
        X.append([math.cos(t) + rng.gauss(0, 0.06), math.sin(t) + rng.gauss(0, 0.06)])
        y_true.append(0)
    for i in range(60):
        t = math.pi * i / 59.0
        X.append([1.0 - math.cos(t) + rng.gauss(0, 0.06), 0.5 - math.sin(t) + rng.gauss(0, 0.06)])
        y_true.append(1)

    # Only 5% labeled (3 per class = 6 out of 120)
    labeled_idx = {0, 30, 59, 60, 90, 119}
    y_semi = [y_true[i] if i in labeled_idx else -1 for i in range(len(X))]

    preds = ex.label_propagation_diffuse(X, y_semi, gamma=12.0, alpha=0.90, max_iter=100)
    acc = sum(1 for yt, yp in zip(y_true, preds) if yt == yp) / len(X)
    assert acc >= 0.90, f"Expected >= 90% accuracy on 5%-labeled moons, got {acc:.2%}"
    print(f"[PASS] label_propagation_diffuse (5%-labeled Moons Accuracy: {acc:.2%})")


if __name__ == "__main__":
    test_transition_matrix()
    test_label_propagation_moons()
    print("\nAll 03.09 verification checks passed!")
