"""
Exercise 03.5.1: Build Gini Impurity, CART Decision Stump/Tree, Random Forest,
and AdaBoost from scratch.

Complete every TODO below, then run:
    python exercises/verify_ex_01.py
"""

import math
import random
from collections import Counter


def gini_impurity(y):
    # TODO 1: Return 1.0 - sum((count_c / N)^2)
    # Hint: Return 0.0 if y is empty.
    raise NotImplementedError("Implement gini_impurity")


def weighted_gini(y, sample_weights):
    # TODO 2: Same formula as gini_impurity, but using sum of weights per class
    # divided by total weight.
    raise NotImplementedError("Implement weighted_gini")


class DecisionStump:
    """Depth-1 weighted CART tree used as weak learner in AdaBoost."""

    def __init__(self):
        self.feature = 0
        self.threshold = 0.0
        self.left_label = 1
        self.right_label = 1

    def fit(self, X, y, sample_weights=None):
        n = len(X)
        d = len(X[0])
        if sample_weights is None:
            sample_weights = [1.0 / n] * n

        # TODO 3: Search all features j and midpoint thresholds between sorted unique values.
        # Minimize weighted child Gini: w_left * weighted_gini(left_y, left_w) + w_right * weighted_gini(right_y, right_w).
        # Store best self.feature, self.threshold, self.left_label, self.right_label (weighted majority).
        raise NotImplementedError("Implement DecisionStump.fit")

    def predict(self, X):
        return [
            self.left_label if row[self.feature] <= self.threshold else self.right_label
            for row in X
        ]


class AdaBoostClassifier:
    """Binary AdaBoost with DecisionStumps. Labels must be {-1, +1}."""

    def __init__(self, n_estimators=25):
        self.n_estimators = n_estimators
        self.stumps = []
        self.alphas = []

    def fit(self, X, y):
        # TODO 4: Implement AdaBoost training loop:
        #   1. Initialize uniform weights w = [1/N] * N
        #   2. Fit a DecisionStump with w
        #   3. Compute weighted error err = sum(w[i] for misclassified i), clipped to [1e-10, 1 - 1e-10]
        #   4. If err >= 0.5: break
        #   5. Compute alpha = 0.5 * math.log((1 - err) / err)
        #   6. Update w[i] = w[i] * math.exp(-alpha * y[i] * pred[i]) and normalize sum(w) == 1
        raise NotImplementedError("Implement AdaBoostClassifier.fit")

    def predict(self, X):
        scores = [0.0] * len(X)
        for stump, alpha in zip(self.stumps, self.alphas):
            for i, p in enumerate(stump.predict(X)):
                scores[i] += alpha * p
        return [1 if s >= 0.0 else -1 for s in scores]
