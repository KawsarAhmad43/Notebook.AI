"""
03.05 - Production CART, Random Forest, AdaBoost & Permutation Importance with scikit-learn.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main():
    X, y = make_classification(
        n_samples=500, n_features=10, n_informative=4, n_redundant=2, random_state=42
    )
    # Append a high-cardinality random ID feature to demonstrate Gini importance trap
    rng = np.random.default_rng(42)
    random_id = rng.integers(0, 500, size=(500, 1))
    X = np.hstack([X, random_id])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

    dt = DecisionTreeClassifier(max_depth=6, random_state=42).fit(X_tr, y_tr)
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).fit(X_tr, y_tr)
    ada = AdaBoostClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)

    for name, m in [("DecisionTree", dt), ("RandomForest", rf), ("AdaBoost", ada)]:
        print(f"{name:14s} | Test Acc: {accuracy_score(y_te, m.predict(X_te)):.3f}")

    # Compare Gini importance vs Permutation importance on the random_id column (index 10)
    perm = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=42)
    print(f"\nRandom ID feature (index 10) Gini importance:        {rf.feature_importances_[10]:.4f}")
    print(f"Random ID feature (index 10) Permutation importance: {perm.importances_mean[10]:.4f}")


if __name__ == "__main__":
    main()
