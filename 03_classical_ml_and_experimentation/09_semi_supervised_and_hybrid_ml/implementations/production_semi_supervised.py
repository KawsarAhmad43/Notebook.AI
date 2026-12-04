"""
03.09 - Production Semi-Supervised & Hybrid ML (Scikit-Learn)
=============================================================
Demonstrates SelfTrainingClassifier, LabelPropagation, LabelSpreading,
and Hybrid K-Means + LogisticRegression on partially labeled moons.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier


def run_production_semi_supervised():
    X, y_true = make_moons(n_samples=400, noise=0.08, random_state=42)
    rng = np.random.RandomState(42)

    # Keep only 5% labeled (20 samples)
    mask = np.zeros(len(X), dtype=bool)
    mask[rng.choice(np.where(y_true == 0)[0], 10, replace=False)] = True
    mask[rng.choice(np.where(y_true == 1)[0], 10, replace=False)] = True
    y_semi = np.where(mask, y_true, -1)

    # 1. Self-Training with confidence threshold=0.90
    st = SelfTrainingClassifier(LogisticRegression(), threshold=0.90, max_iter=10)
    st.fit(X, y_semi)
    print(f"[SelfTraining]      Acc: {accuracy_score(y_true, st.predict(X)):.2%}")

    # 2. Label Propagation (RBF graph)
    lp = LabelPropagation(kernel="rbf", gamma=15.0, max_iter=1000)
    lp.fit(X, y_semi)
    print(f"[LabelPropagation]  Acc: {accuracy_score(y_true, lp.transduction_):.2%}")

    # 3. Label Spreading (soft clamping, more noise-tolerant)
    ls = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2)
    ls.fit(X, y_semi)
    print(f"[LabelSpreading]    Acc: {accuracy_score(y_true, ls.transduction_):.2%}")

    # 4. Hybrid K-Means RBF-distance features + LogisticRegression
    km = KMeans(n_clusters=16, n_init="auto", random_state=42).fit(X)
    dists = km.transform(X)
    feats = np.exp(-2.0 * (dists ** 2))
    clf = LogisticRegression().fit(feats[mask], y_true[mask])
    print(f"[Hybrid KMeans+LR]  Acc: {accuracy_score(y_true, clf.predict(feats)):.2%}")


if __name__ == "__main__":
    run_production_semi_supervised()
