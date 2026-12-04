"""
03.05 - CART Decision Trees, Random Forests & AdaBoost (From Scratch)
Zero-dependency pure Python implementations using only `math`, `random`, and `collections`.
"""

import math
import random
from collections import Counter


def gini_impurity(y, sample_weights=None):
    if not y:
        return 0.0
    if sample_weights is None:
        n = len(y)
        counts = Counter(y)
        return 1.0 - sum((c / n) ** 2 for c in counts.values())

    total_w = sum(sample_weights)
    if total_w <= 0.0:
        return 0.0
    w_counts = {}
    for label, w in zip(y, sample_weights):
        w_counts[label] = w_counts.get(label, 0.0) + w
    return 1.0 - sum((wc / total_w) ** 2 for wc in w_counts.values())


def entropy_impurity(y, sample_weights=None):
    if not y:
        return 0.0
    if sample_weights is None:
        n = len(y)
        counts = Counter(y)
        return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)

    total_w = sum(sample_weights)
    if total_w <= 0.0:
        return 0.0
    w_counts = {}
    for label, w in zip(y, sample_weights):
        w_counts[label] = w_counts.get(label, 0.0) + w
    return -sum(
        (wc / total_w) * math.log2(wc / total_w)
        for wc in w_counts.values()
        if wc > 0
    )


def mse_impurity(y, sample_weights=None):
    if not y:
        return 0.0
    mean_y = sum(y) / len(y)
    return sum((v - mean_y) ** 2 for v in y) / len(y)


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
    """
    CART Decision Tree supporting:
    - Classification: criterion='gini' or 'entropy' (supports sample_weights for AdaBoost)
    - Regression: criterion='mse'
    """

    def __init__(self, max_depth=5, min_samples_split=2, criterion="gini", max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.max_features = max_features
        self.root = None
        self._rng = random.Random(42)

        if criterion == "gini":
            self._impurity_fn = gini_impurity
        elif criterion == "entropy":
            self._impurity_fn = entropy_impurity
        elif criterion == "mse":
            self._impurity_fn = mse_impurity
        else:
            raise ValueError(f"Unknown criterion: {criterion}")

    def _leaf_value(self, y, weights):
        if self.criterion == "mse":
            return sum(y) / len(y)
        if weights is None:
            return Counter(y).most_common(1)[0][0]
        w_counts = {}
        for label, w in zip(y, weights):
            w_counts[label] = w_counts.get(label, 0.0) + w
        return max(w_counts.items(), key=lambda kv: kv[1])[0]

    def _best_split(self, X, y, weights):
        n = len(X)
        d = len(X[0])
        parent_imp = self._impurity_fn(y, weights)
        total_w = sum(weights) if weights is not None else float(n)

        feat_indices = list(range(d))
        if self.max_features is not None and self.max_features < d:
            feat_indices = self._rng.sample(feat_indices, self.max_features)

        best_gain = 0.0
        best_feat = None
        best_thresh = None

        for j in feat_indices:
            vals = sorted(set(row[j] for row in X))
            if len(vals) <= 1:
                continue
            # Midpoint thresholds between consecutive unique sorted values
            thresholds = [(vals[k] + vals[k + 1]) / 2.0 for k in range(len(vals) - 1)]

            for thresh in thresholds:
                left_y, right_y = [], []
                left_w, right_w = ([] if weights is not None else None), (
                    [] if weights is not None else None
                )
                for i, row in enumerate(X):
                    if row[j] <= thresh:
                        left_y.append(y[i])
                        if weights is not None:
                            left_w.append(weights[i])
                    else:
                        right_y.append(y[i])
                        if weights is not None:
                            right_w.append(weights[i])

                if not left_y or not right_y:
                    continue

                lw = sum(left_w) if left_w is not None else float(len(left_y))
                rw = sum(right_w) if right_w is not None else float(len(right_y))
                child_imp = (lw / total_w) * self._impurity_fn(left_y, left_w) + (
                    rw / total_w
                ) * self._impurity_fn(right_y, right_w)
                gain = parent_imp - child_imp

                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_thresh = thresh

        return best_feat, best_thresh, best_gain

    def _build(self, X, y, weights, depth):
        # Stopping conditions: pure node, max depth, or too few samples
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(set(y)) == 1
        ):
            return TreeNode(value=self._leaf_value(y, weights))

        feat, thresh, gain = self._best_split(X, y, weights)
        if feat is None or gain <= 1e-12:
            return TreeNode(value=self._leaf_value(y, weights))

        left_X, left_y, right_X, right_y = [], [], [], []
        left_w, right_w = ([] if weights is not None else None), (
            [] if weights is not None else None
        )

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

        left_child = self._build(left_X, left_y, left_w, depth + 1)
        right_child = self._build(right_X, right_y, right_w, depth + 1)
        return TreeNode(feature=feat, threshold=thresh, left=left_child, right=right_child)

    def fit(self, X, y, sample_weights=None, seed=42):
        self._rng = random.Random(seed)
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


class RandomForestClassifier:
    """Bagging + sqrt(p) random feature subsampling over CART decision trees."""

    def __init__(self, n_estimators=25, max_depth=6, min_samples_split=2, seed=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.seed = seed
        self.trees = []

    def fit(self, X, y):
        rng = random.Random(self.seed)
        n = len(X)
        d = len(X[0])
        max_feat = max(1, int(math.sqrt(d)))
        self.trees = []

        for t in range(self.n_estimators):
            # Bootstrap sample (N rows drawn with replacement)
            indices = [rng.randrange(n) for _ in range(n)]
            X_boot = [X[i] for i in indices]
            y_boot = [y[i] for i in indices]

            tree = CARTDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                criterion="gini",
                max_features=max_feat,
            )
            tree.fit(X_boot, y_boot, seed=self.seed + t)
            self.trees.append(tree)
        return self

    def predict(self, X):
        all_preds = [tree.predict(X) for tree in self.trees]
        out = []
        for i in range(len(X)):
            votes = [all_preds[t][i] for t in range(len(self.trees))]
            out.append(Counter(votes).most_common(1)[0][0])
        return out


class AdaBoostClassifier:
    """
    Binary AdaBoost using Decision Stumps (max_depth=1).
    Labels {0, 1} are mapped internally to {-1, +1}.
    """

    def __init__(self, n_estimators=30):
        self.n_estimators = n_estimators
        self.stumps = []
        self.alphas = []

    def fit(self, X, y):
        n = len(X)
        y_signed = [-1 if v <= 0 else 1 for v in y]
        weights = [1.0 / n] * n
        self.stumps = []
        self.alphas = []

        for t in range(self.n_estimators):
            stump = CARTDecisionTree(max_depth=1, criterion="gini")
            stump.fit(X, y_signed, sample_weights=weights, seed=100 + t)
            preds = stump.predict(X)

            # Weighted classification error
            err = sum(w for w, p, yt in zip(weights, preds, y_signed) if p != yt)
            err = min(max(err, 1e-10), 1.0 - 1e-10)

            # If stump is worse than coin flip, stop early
            if err >= 0.5:
                break

            alpha = 0.5 * math.log((1.0 - err) / err)

            # Reweight: increase weights on misclassified samples
            new_weights = []
            for w, p, yt in zip(weights, preds, y_signed):
                new_weights.append(w * math.exp(-alpha * yt * p))
            total_w = sum(new_weights)
            weights = [w / total_w for w in new_weights]

            self.stumps.append(stump)
            self.alphas.append(alpha)
        return self

    def predict(self, X):
        scores = [0.0] * len(X)
        for stump, alpha in zip(self.stumps, self.alphas):
            preds = stump.predict(X)
            for i, p in enumerate(preds):
                scores[i] += alpha * p
        return [1 if s >= 0.0 else 0 for s in scores]


def make_noisy_circle(n_samples=220, seed=42):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n_samples):
        x1 = rng.uniform(-1.6, 1.6)
        x2 = rng.uniform(-1.6, 1.6)
        label = 1 if (x1 * x1 + x2 * x2) <= 1.25 else 0
        if rng.random() < 0.06:
            label = 1 - label
        X.append([x1, x2, rng.gauss(0, 1), rng.gauss(0, 1)])
        y.append(label)
    return X, y


if __name__ == "__main__":
    print("=== CART vs Random Forest vs AdaBoost on Noisy Circle ===")
    X, y = make_noisy_circle(n_samples=220, seed=42)
    X_tr, y_tr = X[:160], y[:160]
    X_te, y_te = X[160:], y[160:]

    stump = CARTDecisionTree(max_depth=1).fit(X_tr, y_tr)
    deep_tree = CARTDecisionTree(max_depth=8).fit(X_tr, y_tr)
    rf = RandomForestClassifier(n_estimators=25, max_depth=5, seed=42).fit(X_tr, y_tr)
    ada = AdaBoostClassifier(n_estimators=30).fit(X_tr, y_tr)

    for name, model in [
        ("Single Stump (depth=1)", stump),
        ("Deep CART Tree (depth=8)", deep_tree),
        ("Random Forest (25 trees)", rf),
        ("AdaBoost (30 stumps)", ada),
    ]:
        tr_acc = sum(p == yt for p, yt in zip(model.predict(X_tr), y_tr)) / len(y_tr)
        te_acc = sum(p == yt for p, yt in zip(model.predict(X_te), y_te)) / len(y_te)
        print(f"{name:26s} | Train Acc: {tr_acc*100:5.1f}% | Test Acc: {te_acc*100:5.1f}%")
