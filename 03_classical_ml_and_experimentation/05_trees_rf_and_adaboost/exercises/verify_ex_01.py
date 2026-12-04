"""Verification suite for Exercise 03.5.1 (CART & AdaBoost from scratch)."""

import random
from ex_01_trees_rf_adaboost_scratch import (
    AdaBoostClassifier,
    CARTDecisionTree,
    gini_impurity,
)


def test_gini_impurity():
    assert abs(gini_impurity([0, 0, 0, 0]) - 0.0) < 1e-9
    assert abs(gini_impurity([0, 0, 1, 1]) - 0.5) < 1e-9
    assert abs(gini_impurity([0, 1], sample_weights=[0.8, 0.2]) - (1.0 - 0.64 - 0.04)) < 1e-9
    print("[PASS] gini_impurity (unweighted & weighted)")


def test_cart_and_adaboost_nonlinear():
    random.seed(42)
    X, y = [], []
    for _ in range(180):
        x1 = random.uniform(-2.0, 2.0)
        x2 = random.uniform(-2.0, 2.0)
        X.append([x1, x2])
        y.append(1 if (x1 * x1 + x2 * x2) < 1.8 else 0)

    X_tr, y_tr = X[:130], y[:130]
    X_te, y_te = X[130:], y[130:]

    stump = CARTDecisionTree(max_depth=1).fit(X_tr, y_tr)
    stump_acc = sum(p == yt for p, yt in zip(stump.predict(X_te), y_te)) / len(y_te)

    tree = CARTDecisionTree(max_depth=4).fit(X_tr, y_tr)
    tree_acc = sum(p == yt for p, yt in zip(tree.predict(X_te), y_te)) / len(y_te)

    ada = AdaBoostClassifier(n_estimators=30).fit(X_tr, y_tr)
    ada_acc = sum(p == yt for p, yt in zip(ada.predict(X_te), y_te)) / len(y_te)

    assert tree_acc >= 0.85, f"Expected CART depth=4 >= 85%, got {tree_acc*100:.1f}%"
    assert ada_acc >= 0.85, f"Expected AdaBoost >= 85%, got {ada_acc*100:.1f}%"
    assert ada_acc > stump_acc + 0.15, "AdaBoost must strongly beat a single stump"
    print(
        f"[PASS] Stump={stump_acc*100:.1f}% | CART(d=4)={tree_acc*100:.1f}% | AdaBoost={ada_acc*100:.1f}%"
    )


if __name__ == "__main__":
    test_gini_impurity()
    test_cart_and_adaboost_nonlinear()
    print("\nAll 03.05 tests passed!")
