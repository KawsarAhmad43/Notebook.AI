"""
Exercise 03.5.1: Implement Gini impurity, CART Decision Tree splitting,
and AdaBoost weight updates from scratch.

Complete every TODO below, then run:
    python exercises/verify_ex_01.py
"""

import math
from collections import Counter


def gini_impurity(y, sample_weights=None):
    # TODO 1: Compute weighted (or unweighted) Gini impurity:
    #   G = 1.0 - sum_c (w_c / total_w)^2
    raise NotImplementedError("Implement gini_impurity")


class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None


class CARTDecisionTree:
    def __init__(self, max_depth=3, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def _leaf_value(self, y, weights):
        if weights is None:
            return Counter(y).most_common(1)[0][0]
        w_counts = {}
        for label, w in zip(y, weights):
            w_counts[label] = w_counts.get(label, 0.0) + w
        return max(w_counts.items(), key=lambda kv: kv[1])[0]

    def _best_split(self, X, y, weights):
        # TODO 2: For every feature j and midpoint threshold:
        #   Split into left (row[j] <= thresh) and right (row[j] > thresh).
        #   Compute weighted child Gini impurity and gain = parent_gini - child_gini.
        #   Return (best_feat, best_thresh, best_gain).
        raise NotImplementedError("Implement CARTDecisionTree._best_split")

    def _build(self, X, y, weights, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(set(y)) == 1:
            return TreeNode(value=self._leaf_value(y, weights))
        feat, thresh, gain = self._best_split(X, y, weights)
        if feat is None or gain <= 1e-12:
            return TreeNode(value=self._leaf_value(y, weights))

        left_X, left_y, right_X, right_y = [], [], [], []
        left_w = [] if weights is not None else None
        right_w = [] if weights is not None else None
        for i, row in enumerate(X):
            if row[feat] <= thresh:
                left_X.append(row)
                left_y.append(y[i])
                if weights is not None:
                    left_w.append(weights[i])
            else:
                right_X.append(row)
                right_y.append(y[i])
                if weights is not None:
                    right_w.append(weights[i])

        return TreeNode(
            feature=feat,
            threshold=thresh,
            left=self._build(left_X, left_y, left_w, depth + 1),
            right=self._build(right_X, right_y, right_w, depth + 1),
        )

    def fit(self, X, y, sample_weights=None):
        self.root = self._build(X, y, sample_weights, depth=0)
        return self

    def _predict_one(self, row, node):
        if node.is_leaf():
            return node.value
        if row[node.feature] <= node.threshold:
            return self._predict_one(row, node.left)
        return self._predict_one(row, node.right)

    def predict(self, X):
        return [self._predict_one(row, self.root) for row in X]


class AdaBoostClassifier:
    def __init__(self, n_estimators=25):
        self.n_estimators = n_estimators
        self.stumps = []
        self.alphas = []

    def fit(self, X, y):
        # TODO 3: Implement binary AdaBoost with decision stumps (max_depth=1):
        #   1. Map labels {0, 1} -> {-1, +1}; initialize weights = [1/N]*N
        #   2. Fit stump = CARTDecisionTree(max_depth=1).fit(X, y_signed, sample_weights=weights)
        #   3. Compute weighted error err = sum(w for w, p, yt in ... if p != yt)
        #   4. Clamp err to [1e-10, 1-1e-10]; break if err >= 0.5
        #   5. alpha = 0.5 * math.log((1 - err) / err)
        #   6. Update w_i = w_i * math.exp(-alpha * yt * p) and normalize weights to sum to 1.0
        raise NotImplementedError("Implement AdaBoostClassifier.fit")

    def predict(self, X):
        scores = [0.0] * len(X)
        for stump, alpha in zip(self.stumps, self.alphas):
            for i, p in enumerate(stump.predict(X)):
                scores[i] += alpha * p
        return [1 if s >= 0.0 else 0 for s in scores]
