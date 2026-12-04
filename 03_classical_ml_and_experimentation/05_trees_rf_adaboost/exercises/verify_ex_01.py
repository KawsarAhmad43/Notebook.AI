"""Verification suite for Exercise 03.5.1 (Gini, DecisionStump & AdaBoost)."""

import random
from ex_01_trees_rf_adaboost_scratch import (
    AdaBoostClassifier,
    DecisionStump,
    gini_impurity,
    weighted_gini,
)


def test_gini():
    assert abs(gini_impurity([1, 1, 1, 1]) - 0.0) < 1e-9
    assert abs(gini_impurity([1, 1, -1, -1]) - 0.5) < 1e-9
    assert abs(weighted_gini([1, -1], [0.9, 0.1]) - (1.0 - 0.81 - 0.01)) < 1e-9
    print("[PASS] gini_impurity & weighted_gini")


def test_stump_and_adaboost():
    rng = random.Random(42)
    # Non-linear circular boundary: inside radius 1.1 is +1, outside is -1
    X, y = [], []
    for _ in range(160):
        x1 = rng.uniform(-1.6, 1.6)
        x2 = rng.uniform(-1.6, 1.6)
        X.append([x1, x2])
        y.append(1 if (x1 * x1 + x2 * x2) <= 1.2 else -1)

    X_tr, y_tr = X[:120], y[:120]
    X_te, y_te = X[120:], y[120:]

    stump = DecisionStump().fit(X_tr, y_tr)
    stump_acc = sum(p == yt for p, yt in zip(stump.predict(X_te), y_te)) / len(y_te)

    ada = AdaBoostClassifier(n_estimators=30).fit(X_tr, y_tr)
    ada_acc = sum(p == yt for p, yt in zip(ada.predict(X_te), y_te)) / len(y_te)

    assert ada_acc > stump_acc + 0.15, (
        f"AdaBoost ({ada_acc:.2f}) should beat a single stump ({stump_acc:.2f}) by >15%"
    )
    assert ada_acc >= 0.82, f"Expected >= 82% AdaBoost accuracy, got {ada_acc*100:.1f}%"
    print(
        f"[PASS] Single Stump Acc = {stump_acc*100:.1f}% vs "
        f"AdaBoost Acc = {ada_acc*100:.1f}%"
    )


if __name__ == "__main__":
    test_gini()
    test_stump_and_adaboost()
    print("\nAll 03.05 tests passed!")
