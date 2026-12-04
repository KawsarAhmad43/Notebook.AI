"""Verification suite for Exercise 03.4.1 (Dual RBF Kernel SVM via SMO)."""

import math
import random
from ex_01_kernel_svm_scratch import DualKernelSVM, rbf_kernel


def make_circles(n_samples=120, seed=42):
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n_samples):
        label = i % 2
        radius = 0.5 if label == 0 else 1.8
        angle = rng.uniform(0.0, 2.0 * math.pi)
        r = radius + rng.gauss(0.0, 0.12)
        X.append([r * math.cos(angle), r * math.sin(angle)])
        y.append(label)
    return X, y


def test_rbf_kernel():
    assert abs(rbf_kernel([1.0, 2.0], [1.0, 2.0], gamma=1.0) - 1.0) < 1e-9
    val = rbf_kernel([0.0, 0.0], [1.0, 0.0], gamma=0.5)
    assert abs(val - math.exp(-0.5)) < 1e-9
    print("[PASS] rbf_kernel exact values")


def test_concentric_circles_svm():
    X, y = make_circles(n_samples=120, seed=7)
    X_tr, y_tr = X[:90], y[:90]
    X_te, y_te = X[90:], y[90:]

    svm = DualKernelSVM(C=2.0, gamma=1.0, max_passes=25).fit(X_tr, y_tr)
    assert len(svm.sv_alphas) > 0, "Expected non-empty Support Vectors"
    assert all(0.0 < a <= 2.0 + 1e-9 for a in svm.sv_alphas), "Alphas must obey 0 <= alpha <= C"

    preds = svm.predict(X_te)
    acc = sum(p == yt for p, yt in zip(preds, y_te)) / len(y_te)
    assert acc >= 0.90, f"Expected >= 90% accuracy on concentric circles, got {acc*100:.1f}%"
    print(
        f"[PASS] DualKernelSVM RBF accuracy = {acc*100:.1f}% "
        f"(Support Vectors: {len(svm.sv_alphas)}/{len(X_tr)})"
    )


if __name__ == "__main__":
    test_rbf_kernel()
    test_concentric_circles_svm()
    print("\nAll 03.04 tests passed!")
