"""
03.06 - Gradient Boosting, XGBoost & LightGBM Mechanics (100% From Scratch)
==========================================================================
Zero-dependency pure Python implementation of:
1. Quantile Histogram Binner (LightGBM-style O(B) split search).
2. 2nd-Order Gradient Boosted Tree (XGBoost-style g_i, h_i, lambda, gamma).
3. SecondOrderGBDT supporting MSE (regression) and Log-Loss (binary classification).

Run:
    python implementations/gbdt_scratch.py
"""

import math
import random


def sigmoid(z):
    """Numerically stable sigmoid."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


class QuantileHistogramBinner:
    """Maps continuous feature values into discrete quantile bin indices [0, B-1]."""

    def __init__(self, max_bins=16):
        self.max_bins = max_bins
        self.bin_edges = []  # list of sorted threshold lists, one per feature

    def fit(self, X):
        n_samples = len(X)
        n_features = len(X[0])
        self.bin_edges = []
        for f in range(n_features):
            col = sorted(row[f] for row in X)
            edges = []
            if self.max_bins > 1 and n_samples > 1:
                for b in range(1, self.max_bins):
                    idx = int(b * n_samples / self.max_bins)
                    idx = min(max(idx, 0), n_samples - 1)
                    val = col[idx]
                    if not edges or val > edges[-1]:
                        edges.append(val)
            self.bin_edges.append(edges)
        return self

    def transform(self, X):
        binned = []
        for row in X:
            b_row = []
            for f, val in enumerate(row):
                # Binary search for bin index
                edges = self.bin_edges[f]
                lo, hi = 0, len(edges)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if val <= edges[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                b_row.append(lo)
            binned.append(b_row)
        return binned


class TreeNode:
    """Node in a 2nd-order regression tree."""

    def __init__(self, weight=0.0, feature=None, threshold=None, bin_idx=None, left=None, right=None):
        self.weight = weight
        self.feature = feature
        self.threshold = threshold
        self.bin_idx = bin_idx
        self.left = left
        self.right = right

    @property
    def is_leaf(self):
        return self.left is None and self.right is None


class SecondOrderTree:
    """
    Fits a single decision tree to 1st-order gradients (g) and 2nd-order hessians (h)
    using histogram-binned split search and XGBoost's regularized objective:
        w* = -G / (H + reg_lambda)
        Gain = 0.5 * (G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam)) - gamma
    """

    def __init__(self, max_depth=3, reg_lambda=1.0, gamma=0.0, min_child_hessian=1.0):
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_hessian = min_child_hessian
        self.root = None

    def _leaf_weight(self, G, H):
        return -G / (H + self.reg_lambda)

    def _leaf_score(self, G, H):
        return (G * G) / (H + self.reg_lambda)

    def fit(self, X_binned, bin_edges, g, h):
        indices = list(range(len(X_binned)))
        self.root = self._build(X_binned, bin_edges, g, h, indices, depth=0)
        return self

    def _build(self, X_binned, bin_edges, g, h, indices, depth):
        G_total = sum(g[i] for i in indices)
        H_total = sum(h[i] for i in indices)
        leaf_w = self._leaf_weight(G_total, H_total)

        if depth >= self.max_depth or len(indices) < 2:
            return TreeNode(weight=leaf_w)

        n_features = len(X_binned[0])
        parent_score = self._leaf_score(G_total, H_total)
        best_gain = 0.0
        best_split = None  # (feature, bin_idx, threshold, left_indices, right_indices)

        for f in range(n_features):
            n_bins = len(bin_edges[f]) + 1
            if n_bins <= 1:
                continue

            # Build gradient & hessian histograms in O(N_node)
            hist_g = [0.0] * n_bins
            hist_h = [0.0] * n_bins
            for i in indices:
                b = X_binned[i][f]
                hist_g[b] += g[i]
                hist_h[b] += h[i]

            # Sweep left-to-right across bins in O(B)
            G_L, H_L = 0.0, 0.0
            for b in range(n_bins - 1):
                G_L += hist_g[b]
                H_L += hist_h[b]
                G_R = G_total - G_L
                H_R = H_total - H_L

                if H_L < self.min_child_hessian or H_R < self.min_child_hessian:
                    continue

                gain = 0.5 * (
                    self._leaf_score(G_L, H_L) + self._leaf_score(G_R, H_R) - parent_score
                ) - self.gamma

                if gain > best_gain:
                    best_gain = gain
                    threshold = bin_edges[f][b]
                    best_split = (f, b, threshold)

        if best_split is None:
            return TreeNode(weight=leaf_w)

        f, b_idx, threshold = best_split
        left_idx = [i for i in indices if X_binned[i][f] <= b_idx]
        right_idx = [i for i in indices if X_binned[i][f] > b_idx]

        if not left_idx or not right_idx:
            return TreeNode(weight=leaf_w)

        left_node = self._build(X_binned, bin_edges, g, h, left_idx, depth + 1)
        right_node = self._build(X_binned, bin_edges, g, h, right_idx, depth + 1)
        return TreeNode(
            feature=f,
            threshold=threshold,
            bin_idx=b_idx,
            left=left_node,
            right=right_node,
        )

    def predict_one(self, row):
        node = self.root
        while not node.is_leaf:
            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.weight

    def predict(self, X):
        return [self.predict_one(row) for row in X]


class SecondOrderGBDT:
    """
    2nd-order Gradient Boosted Decision Trees supporting:
      - loss='mse': 0.5 * (y - y_hat)^2
      - loss='logloss': binary cross-entropy with logit raw predictions
    """

    def __init__(
        self,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=3,
        reg_lambda=1.0,
        gamma=0.0,
        min_child_hessian=1.0,
        max_bins=16,
        loss="mse",
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_hessian = min_child_hessian
        self.max_bins = max_bins
        self.loss = loss
        self.base_score = 0.0
        self.trees = []
        self.binner = QuantileHistogramBinner(max_bins=max_bins)
        self.train_losses = []
        self.val_losses = []

    def _compute_grad_hess(self, y, raw_preds):
        if self.loss == "mse":
            g = [yp - yt for yp, yt in zip(raw_preds, y)]
            h = [1.0] * len(y)
            return g, h
        elif self.loss == "logloss":
            g, h = [], []
            for yt, yp in zip(y, raw_preds):
                p = sigmoid(yp)
                g.append(p - yt)
                h.append(max(p * (1.0 - p), 1e-16))
            return g, h
        raise ValueError(f"Unsupported loss: {self.loss}")

    def _compute_loss(self, y, raw_preds):
        n = len(y)
        if self.loss == "mse":
            return sum(0.5 * (yp - yt) ** 2 for yt, yp in zip(y, raw_preds)) / n
        elif self.loss == "logloss":
            total = 0.0
            for yt, yp in zip(y, raw_preds):
                p = min(max(sigmoid(yp), 1e-15), 1.0 - 1e-15)
                total += -(yt * math.log(p) + (1.0 - yt) * math.log(1.0 - p))
            return total / n
        raise ValueError(f"Unsupported loss: {self.loss}")

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.trees = []
        self.train_losses = []
        self.val_losses = []

        mean_y = sum(y_train) / len(y_train)
        if self.loss == "mse":
            self.base_score = mean_y
        else:
            p = min(max(mean_y, 1e-6), 1.0 - 1e-6)
            self.base_score = math.log(p / (1.0 - p))

        X_binned = self.binner.fit(X_train).transform(X_train)
        raw_train = [self.base_score] * len(X_train)
        raw_val = [self.base_score] * len(X_val) if X_val is not None else None

        for _ in range(self.n_estimators):
            g, h = self._compute_grad_hess(y_train, raw_train)
            tree = SecondOrderTree(
                max_depth=self.max_depth,
                reg_lambda=self.reg_lambda,
                gamma=self.gamma,
                min_child_hessian=self.min_child_hessian,
            )
            tree.fit(X_binned, self.binner.bin_edges, g, h)
            self.trees.append(tree)

            step_train = tree.predict(X_train)
            raw_train = [r + self.learning_rate * s for r, s in zip(raw_train, step_train)]
            self.train_losses.append(self._compute_loss(y_train, raw_train))

            if X_val is not None and y_val is not None:
                step_val = tree.predict(X_val)
                raw_val = [r + self.learning_rate * s for r, s in zip(raw_val, step_val)]
                self.val_losses.append(self._compute_loss(y_val, raw_val))

        return self

    def predict_raw(self, X):
        preds = [self.base_score] * len(X)
        for tree in self.trees:
            step = tree.predict(X)
            preds = [p + self.learning_rate * s for p, s in zip(preds, step)]
        return preds

    def predict_proba(self, X):
        if self.loss != "logloss":
            raise ValueError("predict_proba is only valid for loss='logloss'")
        return [sigmoid(z) for z in self.predict_raw(X)]

    def predict(self, X):
        if self.loss == "mse":
            return self.predict_raw(X)
        return [1 if p >= 0.5 else 0 for p in self.predict_proba(X)]


def make_synthetic_regression(n=200, seed=42):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        x1 = rng.uniform(-3.0, 3.0)
        x2 = rng.uniform(-3.0, 3.0)
        target = math.sin(x1) * 2.0 + 0.5 * (x2 ** 2) + rng.gauss(0.0, 0.25)
        X.append([x1, x2])
        y.append(target)
    return X, y


def make_synthetic_classification(n=240, seed=7):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        x1 = rng.uniform(-2.0, 2.0)
        x2 = rng.uniform(-2.0, 2.0)
        score = x1 ** 2 + x2 ** 2 - 2.0 + rng.gauss(0.0, 0.25)
        X.append([x1, x2])
        y.append(1 if score > 0 else 0)
    return X, y


if __name__ == "__main__":
    print("=== 1. 2nd-Order GBDT Regression (MSE) ===")
    X_reg, y_reg = make_synthetic_regression(n=200, seed=42)
    X_tr, y_tr = X_reg[:150], y_reg[:150]
    X_va, y_va = X_reg[150:], y_reg[150:]

    reg = SecondOrderGBDT(
        n_estimators=40, learning_rate=0.15, max_depth=3, reg_lambda=1.0, max_bins=16, loss="mse"
    )
    reg.fit(X_tr, y_tr, X_va, y_va)
    for r in [0, 9, 19, 29, 39]:
        print(f"Round {r+1:2d} | Train MSE: {reg.train_losses[r]:.4f} | Val MSE: {reg.val_losses[r]:.4f}")

    print("\n=== 2. 2nd-Order GBDT Binary Classification (Log-Loss) ===")
    X_cls, y_cls = make_synthetic_classification(n=240, seed=7)
    Xc_tr, yc_tr = X_cls[:180], y_cls[:180]
    Xc_va, yc_va = X_cls[180:], y_cls[180:]

    clf = SecondOrderGBDT(
        n_estimators=40, learning_rate=0.2, max_depth=3, reg_lambda=1.0, gamma=0.05, max_bins=16, loss="logloss"
    )
    clf.fit(Xc_tr, yc_tr, Xc_va, yc_va)
    preds = clf.predict(Xc_va)
    acc = sum(1 for yt, yp in zip(yc_va, preds) if yt == yp) / len(yc_va)
    for r in [0, 9, 19, 29, 39]:
        print(f"Round {r+1:2d} | Train LogLoss: {clf.train_losses[r]:.4f} | Val LogLoss: {clf.val_losses[r]:.4f}")
    print(f"Final Validation Accuracy: {acc:.2%}")
