"""
03.09 - Hybrid & Semi-Supervised ML (100% From Scratch)
======================================================
Zero-dependency pure Python implementation of:
1. LogisticRegressionBase (clean binary classifier for labeled subsets).
2. SelfTrainingClassifier (Confidence-Gated Pseudo-Labeling).
3. LabelPropagation (RBF similarity graph + clamped iterative diffusion).
4. HybridClusterSupervised (K-Means++ unsupervised features + supervised classifier).

Run:
    python implementations/semi_supervised_scratch.py
"""

import math
import random


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def sq_dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


class LogisticRegressionBase:
    """Simple L2-regularized binary logistic regression."""

    def __init__(self, lr=0.2, l2=1e-3, epochs=250):
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.w = []
        self.b = 0.0

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        self.w = [0.0] * d
        self.b = 0.0
        for _ in range(self.epochs):
            gw = [0.0] * d
            gb = 0.0
            for xi, yi in zip(X, y):
                z = sum(wj * xj for wj, xj in zip(self.w, xi)) + self.b
                err = sigmoid(z) - yi
                for j in range(d):
                    gw[j] += err * xi[j]
                gb += err
            for j in range(d):
                self.w[j] -= self.lr * (gw[j] / n + self.l2 * self.w[j])
            self.b -= self.lr * (gb / n)
        return self

    def predict_proba(self, X):
        return [sigmoid(sum(wj * xj for wj, xj in zip(self.w, xi)) + self.b) for xi in X]

    def predict(self, X):
        return [1 if p >= 0.5 else 0 for p in self.predict_proba(X)]


class SelfTrainingClassifier:
    """
    Confidence-gated pseudo-labeling:
      - Train base model on labeled set L.
      - Predict probabilities on remaining unlabeled set U.
      - Move samples with max(p, 1-p) >= threshold into L with pseudo-labels.
      - Repeat until no confident samples remain or max_iter reached.
    """

    def __init__(self, threshold=0.90, max_iter=10):
        self.threshold = threshold
        self.max_iter = max_iter
        self.base_model = LogisticRegressionBase(lr=0.3, epochs=250)
        self.pseudo_added_history_ = []

    def fit(self, X_all, y_all):
        """y_all uses -1 for unlabeled samples and {0, 1} for labeled samples."""
        labeled_idx = [i for i, y in enumerate(y_all) if y != -1]
        unlabeled_idx = [i for i, y in enumerate(y_all) if y == -1]
        pseudo_y = list(y_all)
        self.pseudo_added_history_ = []

        for _ in range(self.max_iter):
            X_L = [X_all[i] for i in labeled_idx]
            y_L = [pseudo_y[i] for i in labeled_idx]
            self.base_model.fit(X_L, y_L)

            if not unlabeled_idx:
                break

            probs = self.base_model.predict_proba([X_all[i] for i in unlabeled_idx])
            newly_labeled = []
            still_unlabeled = []
            for idx, p in zip(unlabeled_idx, probs):
                conf = max(p, 1.0 - p)
                if conf >= self.threshold:
                    pseudo_y[idx] = 1 if p >= 0.5 else 0
                    newly_labeled.append(idx)
                else:
                    still_unlabeled.append(idx)

            self.pseudo_added_history_.append(len(newly_labeled))
            if not newly_labeled:
                break
            labeled_idx.extend(newly_labeled)
            unlabeled_idx = still_unlabeled

        # Final fit on all labeled + pseudo-labeled points
        X_L = [X_all[i] for i in labeled_idx]
        y_L = [pseudo_y[i] for i in labeled_idx]
        self.base_model.fit(X_L, y_L)
        return self

    def predict(self, X):
        return self.base_model.predict(X)


class LabelPropagation:
    """
    Graph-Based Label Propagation with RBF kernel:
      W_ij = exp(-gamma * ||x_i - x_j||^2)
      T = row_normalize(W)
      Y^(t+1) = alpha * (T @ Y^(t)) + (1 - alpha) * Y_0
    with labeled rows clamped to their true one-hot labels Y_0.
    """

    def __init__(self, gamma=5.0, alpha=0.85, max_iter=100, tol=1e-5):
        self.gamma = gamma
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.label_distributions_ = []
        self.transduction_ = []

    def fit(self, X_all, y_all):
        n = len(X_all)
        # 1. Build RBF similarity matrix W and row-normalize to transition matrix T
        T = [[0.0] * n for _ in range(n)]
        for i in range(n):
            row_sum = 0.0
            for j in range(n):
                w = math.exp(-self.gamma * sq_dist(X_all[i], X_all[j]))
                T[i][j] = w
                row_sum += w
            row_sum = max(row_sum, 1e-12)
            T[i] = [w / row_sum for w in T[i]]

        # 2. Initialize one-hot label matrix Y_0 (unlabeled rows = [0.0, 0.0])
        Y0 = []
        is_labeled = []
        for y in y_all:
            if y == 0:
                Y0.append([1.0, 0.0])
                is_labeled.append(True)
            elif y == 1:
                Y0.append([0.0, 1.0])
                is_labeled.append(True)
            else:
                Y0.append([0.0, 0.0])
                is_labeled.append(False)

        Y = [list(r) for r in Y0]

        # 3. Iterative diffusion with clamping on labeled nodes
        for _ in range(self.max_iter):
            Y_next = [[0.0, 0.0] for _ in range(n)]
            max_diff = 0.0
            for i in range(n):
                if is_labeled[i]:
                    Y_next[i] = list(Y0[i])
                else:
                    p0 = sum(T[i][j] * Y[j][0] for j in range(n))
                    p1 = sum(T[i][j] * Y[j][1] for j in range(n))
                    Y_next[i][0] = self.alpha * p0 + (1.0 - self.alpha) * Y0[i][0]
                    Y_next[i][1] = self.alpha * p1 + (1.0 - self.alpha) * Y0[i][1]
                max_diff = max(
                    max_diff,
                    abs(Y_next[i][0] - Y[i][0]),
                    abs(Y_next[i][1] - Y[i][1]),
                )
            Y = Y_next
            if max_diff < self.tol:
                break

        self.label_distributions_ = Y
        self.transduction_ = [1 if r[1] >= r[0] else 0 for r in Y]
        return self


class HybridClusterSupervised:
    """
    Hybrid Unsupervised + Supervised model:
      1. Run K-Means++ on ALL data (labeled + unlabeled) to discover k cluster centroids.
      2. Transform every point into k RBF-similarity features to those centroids.
      3. Train a supervised LogisticRegressionBase on the labeled subset using those
         cluster-structure features (allowing a linear model to solve non-linear moons!).
    """

    def __init__(self, n_clusters=8, gamma=2.0, seed=42):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.seed = seed
        self.centroids = []
        self.clf = LogisticRegressionBase(lr=0.4, l2=1e-3, epochs=300)

    def _fit_kmeans(self, X, max_iter=30):
        rng = random.Random(self.seed)
        centroids = [list(rng.choice(X))]
        for _ in range(1, self.n_clusters):
            dists = [min(sq_dist(x, c) for c in centroids) for x in X]
            total = sum(dists) or 1.0
            r = rng.uniform(0.0, total)
            cum = 0.0
            chosen = X[-1]
            for x, d in zip(X, dists):
                cum += d
                if cum >= r:
                    chosen = x
                    break
            centroids.append(list(chosen))

        dim = len(X[0])
        for _ in range(max_iter):
            groups = [[] for _ in range(self.n_clusters)]
            for x in X:
                best_c = min(range(self.n_clusters), key=lambda k: sq_dist(x, centroids[k]))
                groups[best_c].append(x)
            for k in range(self.n_clusters):
                if groups[k]:
                    centroids[k] = [sum(p[j] for p in groups[k]) / len(groups[k]) for j in range(dim)]
        self.centroids = centroids

    def _featurize(self, X):
        feats = []
        for x in X:
            row = [math.exp(-self.gamma * sq_dist(x, c)) for c in self.centroids]
            feats.append(row)
        return feats

    def fit(self, X_all, y_all):
        self._fit_kmeans(X_all)
        X_feats = self._featurize(X_all)
        X_L = [X_feats[i] for i, y in enumerate(y_all) if y != -1]
        y_L = [y for y in y_all if y != -1]
        self.clf.fit(X_L, y_L)
        return self

    def predict(self, X):
        return self.clf.predict(self._featurize(X))


def make_two_moons(n_samples=160, seed=42):
    rng = random.Random(seed)
    X, y = [], []
    half = n_samples // 2
    for i in range(half):
        t = math.pi * i / (half - 1)
        X.append([math.cos(t) + rng.gauss(0, 0.08), math.sin(t) + rng.gauss(0, 0.08)])
        y.append(0)
    for i in range(half):
        t = math.pi * i / (half - 1)
        X.append([1.0 - math.cos(t) + rng.gauss(0, 0.08), 0.5 - math.sin(t) + rng.gauss(0, 0.08)])
        y.append(1)
    return X, y


if __name__ == "__main__":
    X, y_true = make_two_moons(n_samples=160, seed=42)
    rng = random.Random(7)

    # Keep only ~7.5% labeled (6 per class = 12 labeled, 148 unlabeled)
    c0_idx = [i for i, y in enumerate(y_true) if y == 0]
    c1_idx = [i for i, y in enumerate(y_true) if y == 1]
    labeled_set = set(rng.sample(c0_idx, 6) + rng.sample(c1_idx, 6))
    y_semi = [y_true[i] if i in labeled_set else -1 for i in range(len(X))]

    # 1. Supervised-only baseline on 12 labeled points
    X_L = [X[i] for i in labeled_set]
    y_L = [y_true[i] for i in labeled_set]
    sup = LogisticRegressionBase(lr=0.3, epochs=250).fit(X_L, y_L)
    sup_preds = sup.predict(X)
    sup_acc = sum(1 for yt, yp in zip(y_true, sup_preds) if yt == yp) / len(X)

    # 2. Confidence-gated Self-Training
    st = SelfTrainingClassifier(threshold=0.88, max_iter=8).fit(X, y_semi)
    st_preds = st.predict(X)
    st_acc = sum(1 for yt, yp in zip(y_true, st_preds) if yt == yp) / len(X)

    # 3. Graph Label Propagation
    lp = LabelPropagation(gamma=10.0, alpha=0.90, max_iter=100).fit(X, y_semi)
    lp_acc = sum(1 for yt, yp in zip(y_true, lp.transduction_) if yt == yp) / len(X)

    # 4. Hybrid Cluster + Supervised
    hyb = HybridClusterSupervised(n_clusters=10, gamma=2.5, seed=42).fit(X, y_semi)
    hyb_preds = hyb.predict(X)
    hyb_acc = sum(1 for yt, yp in zip(y_true, hyb_preds) if yt == yp) / len(X)

    print(f"Labeled: {len(labeled_set)}/{len(X)} ({len(labeled_set)/len(X):.1%})")
    print(f"[Supervised-Only Linear]     Accuracy: {sup_acc:.2%}")
    print(f"[Self-Training (tau=0.88)]   Accuracy: {st_acc:.2%} | Pseudo-added/iter: {st.pseudo_added_history_}")
    print(f"[Graph Label Propagation]    Accuracy: {lp_acc:.2%}")
    print(f"[Hybrid Cluster-Supervised]  Accuracy: {hyb_acc:.2%}")
