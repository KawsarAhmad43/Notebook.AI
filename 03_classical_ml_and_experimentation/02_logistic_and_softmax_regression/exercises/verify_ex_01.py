"""Verification suite for Exercise 03.2.1 (Stable Softmax Regression)."""

import math
import random
from ex_01_softmax_scratch import SoftmaxRegression, log_sum_exp, softmax_row


def test_numerical_stability():
    probs = softmax_row([1000.0, 1001.0, 999.0])
    assert abs(sum(probs) - 1.0) < 1e-9, "Softmax must sum to 1.0"
    assert probs[1] > probs[0] > probs[2]
    lse = log_sum_exp([1000.0, 1000.0])
    assert abs(lse - (1000.0 + math.log(2.0))) < 1e-9
    print("[PASS] Numerical stability on huge logits [1000, 1001, 999]")


def test_finite_difference_gradient():
    random.seed(9)
    X = [[random.gauss(0, 1), random.gauss(0, 1)] for _ in range(15)]
    y = [i % 3 for i in range(15)]
    model = SoftmaxRegression(num_classes=3, l2=1e-3)
    model.W = [[0.2, -0.1, 0.05], [-0.15, 0.3, -0.2]]
    model.b = [0.1, -0.1, 0.0]

    grad_W, grad_b = model.compute_gradients(X, y)
    eps = 1e-5
    max_err = 0.0
    for j in range(2):
        for k in range(3):
            orig = model.W[j][k]
            model.W[j][k] = orig + eps
            lp = model.cross_entropy_loss(X, y)
            model.W[j][k] = orig - eps
            lm = model.cross_entropy_loss(X, y)
            model.W[j][k] = orig
            num = (lp - lm) / (2 * eps)
            max_err = max(max_err, abs(num - grad_W[j][k]))

    assert max_err < 1e-7, f"Gradient check failed! max_err={max_err}"
    print(f"[PASS] Analytical vs finite-difference gradient check (max_err={max_err:.2e})")


def test_multiclass_classification():
    random.seed(42)
    centers = [(-2.0, -2.0), (2.0, -2.0), (0.0, 2.2)]
    X, y = [], []
    for _ in range(180):
        c = random.randint(0, 2)
        cx, cy = centers[c]
        X.append([cx + random.gauss(0, 0.6), cy + random.gauss(0, 0.6)])
        y.append(c)

    model = SoftmaxRegression(num_classes=3, lr=0.2, epochs=250).fit(X[:135], y[:135])
    preds = model.predict(X[135:])
    acc = sum(p == yt for p, yt in zip(preds, y[135:])) / 45
    assert acc >= 0.90, f"Expected >= 90% accuracy, got {acc*100:.1f}%"
    print(f"[PASS] 3-class Softmax Regression accuracy = {acc*100:.1f}%")


if __name__ == "__main__":
    test_numerical_stability()
    test_finite_difference_gradient()
    test_multiclass_classification()
    print("\nAll 03.02 tests passed!")
