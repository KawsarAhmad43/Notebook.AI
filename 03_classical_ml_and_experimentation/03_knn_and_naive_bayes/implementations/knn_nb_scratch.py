"""
03.03 - k-Nearest Neighbors (k-NN) & Naive Bayes (Gaussian / Multinomial) From Scratch
Zero-dependency pure Python implementations using only `math` and `random`.
"""

import math
import random
from collections import Counter


def euclidean_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def manhattan_distance(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


def cosine_distance(a, b):
    dot_ab = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 1.0
    sim = dot_ab / (norm_a * norm_b)
    return 1.0 - max(-1.0, min(1.0, sim))


DISTANCE_METRICS = {
    "euclidean": euclidean_distance,
    "manhattan": manhattan_distance,
    "cosine": cosine_distance,
}


class KNNClassifier:
    """Lazy k-Nearest Neighbors classifier supporting uniform or inverse-distance weights."""

    def __init__(self, k=5, metric="euclidean", weights="uniform"):
        if metric not in DISTANCE_METRICS:
            raise ValueError(f"Unsupported metric: {metric}")
        self.k = k
        self.metric = metric
        self.weights = weights
        self._dist_fn = DISTANCE_METRICS[metric]
        self.X_train = []
        self.y_train = []

    def fit(self, X, y):
        # Lazy learner: simply store training data
        self.X_train = [row[:] for row in X]
        self.y_train = list(y)
        return self

    def _predict_one(self, x):
        dists = [
            (self._dist_fn(x, x_tr), y_tr)
            for x_tr, y_tr in zip(self.X_train, self.y_train)
        ]
        dists.sort(key=lambda pair: pair[0])
        k_nearest = dists[: self.k]

        if self.weights == "uniform":
            counts = Counter(label for _, label in k_nearest)
            return counts.most_common(1)[0][0]

        # Distance-weighted voting: closer neighbors get higher weight
        scores = {}
        for d, label in k_nearest:
            w = 1.0 / (d + 1e-9)
            scores[label] = scores.get(label, 0.0) + w
        return max(scores.items(), key=lambda kv: kv[1])[0]

    def predict(self, X):
        return [self._predict_one(row) for row in X]


class KNNRegressor:
    """Lazy k-Nearest Neighbors regressor (mean or distance-weighted mean)."""

    def __init__(self, k=5, metric="euclidean", weights="uniform"):
        self.k = k
        self.metric = metric
        self.weights = weights
        self._dist_fn = DISTANCE_METRICS[metric]
        self.X_train = []
        self.y_train = []

    def fit(self, X, y):
        self.X_train = [row[:] for row in X]
        self.y_train = list(y)
        return self

    def _predict_one(self, x):
        dists = [
            (self._dist_fn(x, x_tr), y_tr)
            for x_tr, y_tr in zip(self.X_train, self.y_train)
        ]
        dists.sort(key=lambda pair: pair[0])
        k_nearest = dists[: self.k]

        if self.weights == "uniform":
            return sum(val for _, val in k_nearest) / len(k_nearest)

        num, den = 0.0, 0.0
        for d, val in k_nearest:
            w = 1.0 / (d + 1e-9)
            num += w * val
            den += w
        return num / den

    def predict(self, X):
        return [self._predict_one(row) for row in X]


class GaussianNaiveBayes:
    """
    Continuous-feature Naive Bayes assuming P(x_j | y=c) ~ Normal(mu_{c,j}, var_{c,j}).
    Operates entirely in log-space to avoid floating-point underflow.
    """

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes = []
        self.log_priors = {}
        self.means = {}
        self.vars = {}

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        self.classes = sorted(set(y))

        # Global max variance for numerical smoothing (matches sklearn convention)
        global_vars = []
        for j in range(d):
            col = [X[i][j] for i in range(n)]
            m = sum(col) / n
            global_vars.append(sum((v - m) ** 2 for v in col) / n)
        eps = self.var_smoothing * (max(global_vars) if global_vars else 1.0)

        for c in self.classes:
            X_c = [X[i] for i in range(n) if y[i] == c]
            n_c = len(X_c)
            self.log_priors[c] = math.log(n_c / n)
            self.means[c] = [
                sum(X_c[i][j] for i in range(n_c)) / n_c for j in range(d)
            ]
            self.vars[c] = [
                sum((X_c[i][j] - self.means[c][j]) ** 2 for i in range(n_c)) / n_c + eps
                for j in range(d)
            ]
        return self

    def _joint_log_likelihood(self, x):
        scores = {}
        for c in self.classes:
            log_prob = self.log_priors[c]
            for j, x_j in enumerate(x):
                mu = self.means[c][j]
                var = self.vars[c][j]
                log_prob += -0.5 * math.log(2.0 * math.pi * var) - ((x_j - mu) ** 2) / (2.0 * var)
            scores[c] = log_prob
        return scores

    def predict(self, X):
        return [
            max(self._joint_log_likelihood(row).items(), key=lambda kv: kv[1])[0]
            for row in X
        ]


class MultinomialNaiveBayes:
    """
    Count-feature Naive Bayes (e.g., bag-of-words text classification) with
    Laplace/Lidstone smoothing (+alpha) computed in log-space.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = []
        self.log_priors = {}
        self.log_feature_probs = {}

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        self.classes = sorted(set(y))

        for c in self.classes:
            X_c = [X[i] for i in range(n) if y[i] == c]
            self.log_priors[c] = math.log(len(X_c) / n)

            # Sum counts per feature j across all docs in class c
            feature_counts = [sum(row[j] for row in X_c) for j in range(d)]
            total_count = sum(feature_counts)
            denom = total_count + self.alpha * d

            self.log_feature_probs[c] = [
                math.log((cnt + self.alpha) / denom) for cnt in feature_counts
            ]
        return self

    def _joint_log_likelihood(self, x):
        scores = {}
        for c in self.classes:
            log_prob = self.log_priors[c]
            lfp = self.log_feature_probs[c]
            for j, count in enumerate(x):
                if count > 0:
                    log_prob += count * lfp[j]
            scores[c] = log_prob
        return scores

    def predict_proba(self, X):
        probs_out = []
        for row in X:
            jll = self._joint_log_likelihood(row)
            m = max(jll.values())
            exps = {c: math.exp(v - m) for c, v in jll.items()}
            s = sum(exps.values())
            probs_out.append({c: exps[c] / s for c in self.classes})
        return probs_out

    def predict(self, X):
        return [
            max(self._joint_log_likelihood(row).items(), key=lambda kv: kv[1])[0]
            for row in X
        ]


if __name__ == "__main__":
    random.seed(42)

    print("=== 1. k-NN Classifier & Gaussian NB on 2D Clusters ===")
    centers = [(-2.0, -2.0), (2.0, -2.0), (0.0, 2.5)]
    X_pts, y_pts = [], []
    for _ in range(180):
        c = random.randint(0, 2)
        cx, cy = centers[c]
        X_pts.append([cx + random.gauss(0, 0.9), cy + random.gauss(0, 0.9)])
        y_pts.append(c)

    X_tr, y_tr = X_pts[:135], y_pts[:135]
    X_te, y_te = X_pts[135:], y_pts[135:]

    knn = KNNClassifier(k=5, metric="euclidean").fit(X_tr, y_tr)
    gnb = GaussianNaiveBayes().fit(X_tr, y_tr)
    acc_knn = sum(p == yt for p, yt in zip(knn.predict(X_te), y_te)) / len(y_te)
    acc_gnb = sum(p == yt for p, yt in zip(gnb.predict(X_te), y_te)) / len(y_te)
    print(f"k-NN (k=5) Test Accuracy:     {acc_knn * 100:.1f}%")
    print(f"Gaussian NB Test Accuracy:    {acc_gnb * 100:.1f}%")

    print("\n=== 2. Multinomial NB on Spam vs Ham Word Counts ===")
    # Vocab: [free, win, offer, meeting, project, report]
    X_docs = [
        [3, 2, 2, 0, 0, 0],  # spam
        [2, 1, 3, 0, 0, 0],  # spam
        [1, 3, 1, 0, 1, 0],  # spam
        [0, 0, 0, 2, 3, 1],  # ham
        [0, 0, 1, 3, 2, 2],  # ham
        [0, 0, 0, 1, 2, 3],  # ham
    ]
    y_docs = ["spam", "spam", "spam", "ham", "ham", "ham"]

    mnb = MultinomialNaiveBayes(alpha=1.0).fit(X_docs, y_docs)
    # Test doc contains 'meeting' AND 'free' (unseen combo, plus 0-count words)
    test_docs = [
        [2, 1, 0, 0, 0, 0],  # clearly spam
        [0, 0, 0, 2, 2, 1],  # clearly ham
    ]
    print("Predictions:", mnb.predict(test_docs))
    print("Probabilities:", [{k: round(v, 4) for k, v in p.items()} for p in mnb.predict_proba(test_docs)])
