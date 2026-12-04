"""
03.05 - Production CART Trees, Random Forests, AdaBoost & Permutation Importance
with scikit-learn.
"""

import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main():
    X_core, y = make_moons(n_samples=400, noise=0.25, random_state=42)
    # Append a high-cardinality random ID feature to demonstrate Gini importance trap
    rng = np.random.RandomState(42)
    noisy_id = rng.randint(0, 1000, size=(len(X_core), 1))
    X = np.hstack([X_core, noisy_id])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

    dt = DecisionTreeClassifier(max_depth=6, random_state=42).fit(X_tr, y_tr)
    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42).fit(X_tr, y_tr)
    ada = AdaBoostClassifier(n_estimators=50, random_state=42).fit(X_tr, y_tr)

    for name, m in [("DecisionTree", dt), ("RandomForest", rf), ("AdaBoost", ada)]:
        print(f"{name:14s} | Test Acc: {accuracy_score(y_te, m.predict(X_te)):.3f}")

    # Compare Gini impurity importance vs Permutation importance on test set
    perm = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=42)
    print("\nFeature importances [x1, x2, random_id]:")
    print("  RF Gini importance:       ", np.round(rf.feature_importances_, 3).tolist())
    print("  RF Permutation importance:", np.round(perm.importances_mean, 3).tolist())


if __name__ == "__main__":
    main()
