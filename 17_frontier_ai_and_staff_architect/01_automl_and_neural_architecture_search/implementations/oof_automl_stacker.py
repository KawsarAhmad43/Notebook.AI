"""
From-Scratch Out-of-Fold (OOF) Multi-Model Tabular AutoML Stacker (Pure Python).

Demonstrates:
1. Three diverse base learners (LogisticRegression, DecisionStumpEnsemble, KNN).
2. K-Fold cross-validation producing strictly Out-of-Fold (OOF) predictions.
3. Why in-fold stacking leaks target information and inflates training metrics.
4. Training a meta-learner on OOF probabilities to outperform individual models.
"""

import math
import random


def make_nonlinear_dataset(n_samples=240, seed=42):
    """Create a 2D binary classification dataset with a curved boundary."""
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n_samples):
        x1 = rng.uniform(-2.0, 2.0)
        x2 = rng.uniform(-2.0, 2.0)
        # Curved boundary: circle + slight linear tilt + label noise
        score = (x1 ** 2 + x2 ** 2 - 2.2) + 0.35 * x1 - 0.25 * x2
        label = 1 if (score + rng.gauss(0.0, 0.25)) > 0 else 0
        X.append([x1, x2])
        y.append(label)
    return X, y


def sigmoid(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def accuracy(y_true, y_prob):
    correct = sum(1 for yt, yp in zip(y_true, y_prob) if (yp >= 0.5) == (yt == 1))
    return correct / len(y_true)


def log_loss(y_true, y_prob):
    eps = 1e-12
    total = 0.0
    for yt, yp in zip(y_true, y_prob):
        p = max(eps, min(1.0 - eps, yp))
        total -= yt * math.log(p) + (1 - yt) * math.log(1.0 - p)
    return total / len(y_true)


class LogisticRegressionGD:
    """Pure-Python L2-regularized logistic regression via gradient descent."""

    def __init__(self, lr=0.1, epochs=250, l2=1e-3):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.w = []
        self.b = 0.0

    def fit(self, X, y):
        n_features = len(X[0])
        self.w = [0.0] * n_features
        self.b = 0.0
        n = len(X)
        for _ in range(self.epochs):
            dw = [0.0] * n_features
            db = 0.0
            for xi, yi in zip(X, y):
                z = sum(wj * xij for wj, xij in zip(self.w, xi)) + self.b
                err = sigmoid(z) - yi
                for j in range(n_features):
                    dw[j] += err * xi[j]
                db += err
            for j in range(n_features):
                self.w[j] -= self.lr * (dw[j] / n + self.l2 * self.w[j])
            self.b -= self.lr * (db / n)
        return self

    def predict_proba(self, X):
        probs = []
        for xi in X:
            z = sum(wj * xij for wj, xij in zip(self.w, xi)) + self.b
            probs.append(sigmoid(z))
        return probs


class KNNClassifier:
    """Pure-Python k-Nearest Neighbors classifier returning class-1 probabilities."""

    def __init__(self, k=9):
        self.k = k
        self.X_train = []
        self.y_train = []

    def fit(self, X, y):
        self.X_train = [row[:] for row in X]
        self.y_train = y[:]
        return self

    def predict_proba(self, X):
        probs = []
        for xi in X:
            dists = []
            for xtr, ytr in zip(self.X_train, self.y_train):
                d2 = sum((a - b) ** 2 for a, b in zip(xi, xtr))
                dists.append((d2, ytr))
            dists.sort(key=lambda t: t[0])
            top_k = dists[: self.k]
            probs.append(sum(label for _, label in top_k) / len(top_k))
        return probs


class StumpBoostClassifier:
    """Simple pure-Python gradient-boosted decision stumps for tabular non-linearity."""

    def __init__(self, n_estimators=25, lr=0.35):
        self.n_estimators = n_estimators
        self.lr = lr
        self.stumps = []
        self.base_score = 0.0

    def _fit_stump(self, X, residuals):
        n_features = len(X[0])
        best_loss = float("inf")
        best_stump = (0, 0.0, 0.0, 0.0)
        for j in range(n_features):
            vals = sorted(set(row[j] for row in X))
            thresholds = [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)]
            # Subsample thresholds for speed
            step = max(1, len(thresholds) // 16)
            for thr in thresholds[::step]:
                left_r = [r for row, r in zip(X, residuals) if row[j] <= thr]
                right_r = [r for row, r in zip(X, residuals) if row[j] > thr]
                if not left_r or not right_r:
                    continue
                l_mean = sum(left_r) / len(left_r)
                r_mean = sum(right_r) / len(right_r)
                loss = sum((r - l_mean) ** 2 for r in left_r) + sum(
                    (r - r_mean) ** 2 for r in right_r
                )
                if loss < best_loss:
                    best_loss = loss
                    best_stump = (j, thr, l_mean, r_mean)
        return best_stump

    def fit(self, X, y):
        pos_rate = max(1e-4, min(1 - 1e-4, sum(y) / len(y)))
        self.base_score = math.log(pos_rate / (1.0 - pos_rate))
        raw_preds = [self.base_score] * len(X)
        self.stumps = []
        for _ in range(self.n_estimators):
            probs = [sigmoid(f) for f in raw_preds]
            residuals = [yi - pi for yi, pi in zip(y, probs)]
            stump = self._fit_stump(X, residuals)
            j, thr, l_val, r_val = stump
            self.stumps.append(stump)
            for idx, row in enumerate(X):
                raw_preds[idx] += self.lr * (l_val if row[j] <= thr else r_val)
        return self

    def predict_proba(self, X):
        probs = []
        for row in X:
            score = self.base_score
            for j, thr, l_val, r_val in self.stumps:
                score += self.lr * (l_val if row[j] <= thr else r_val)
            probs.append(sigmoid(score))
        return probs


def kfold_indices(n_samples, n_splits=5, seed=42):
    """Deterministic K-fold index splitter."""
    indices = list(range(n_samples))
    random.Random(seed).shuffle(indices)
    folds = []
    fold_size = n_samples // n_splits
    for k in range(n_splits):
        start = k * fold_size
        end = n_samples if k == n_splits - 1 else (k + 1) * fold_size
        val_idx = indices[start:end]
        val_set = set(val_idx)
        train_idx = [i for i in indices if i not in val_set]
        folds.append((train_idx, val_idx))
    return folds


def build_oof_stacker(model_factories, X_train, y_train, X_test, n_splits=5):
    """
    Fit base models across K folds to build Out-of-Fold (OOF) meta-features.
    Returns (oof_meta_train, test_meta_features, fold_models).
    """
    n_train = len(X_train)
    n_test = len(X_test)
    n_models = len(model_factories)

    oof_features = [[0.0] * n_models for _ in range(n_train)]
    test_features = [[0.0] * n_models for _ in range(n_test)]
    folds = kfold_indices(n_train, n_splits=n_splits)

    for m_idx, factory in enumerate(model_factories):
        for train_idx, val_idx in folds:
            X_tr = [X_train[i] for i in train_idx]
            y_tr = [y_train[i] for i in train_idx]
            X_va = [X_train[i] for i in val_idx]

            model = factory().fit(X_tr, y_tr)
            val_probs = model.predict_proba(X_va)
            for local_i, global_i in enumerate(val_idx):
                oof_features[global_i][m_idx] = val_probs[local_i]

            test_probs = model.predict_proba(X_test)
            for i in range(n_test):
                test_features[i][m_idx] += test_probs[i] / n_splits

    meta_learner = LogisticRegressionGD(lr=0.5, epochs=400, l2=1e-3).fit(
        oof_features, y_train
    )
    return oof_features, test_features, meta_learner


def demonstrate_infold_leakage(model_factories, X_train, y_train, X_test, y_test):
    """
    ANTI-PATTERN: Fit base models on ALL of X_train and use in-fold predictions
    to train the meta-learner. KNN (k=1 or low k) memorizes X_train, tricking the
    meta-learner into putting almost all weight on the overfit model.
    """
    n_models = len(model_factories)
    infold_features = [[0.0] * n_models for _ in range(len(X_train))]
    test_features = [[0.0] * n_models for _ in range(len(X_test))]

    for m_idx, factory in enumerate(model_factories):
        model = factory().fit(X_train, y_train)
        tr_probs = model.predict_proba(X_train)
        te_probs = model.predict_proba(X_test)
        for i, p in enumerate(tr_probs):
            infold_features[i][m_idx] = p
        for i, p in enumerate(te_probs):
            test_features[i][m_idx] = p

    leaky_meta = LogisticRegressionGD(lr=0.5, epochs=400, l2=1e-3).fit(
        infold_features, y_train
    )
    train_acc = accuracy(y_train, leaky_meta.predict_proba(infold_features))
    test_acc = accuracy(y_test, leaky_meta.predict_proba(test_features))
    return leaky_meta.w, train_acc, test_acc


if __name__ == "__main__":
    X, y = make_nonlinear_dataset(n_samples=260, seed=7)
    split = 180
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    factories = [
        lambda: LogisticRegressionGD(lr=0.15, epochs=250),
        lambda: StumpBoostClassifier(n_estimators=25, lr=0.35),
        lambda: KNNClassifier(k=3),
    ]
    names = ["LogisticRegression", "StumpBoost", "KNN(k=3)"]

    print("=== 1. Individual Base Models on Test Set ===")
    for name, factory in zip(names, factories):
        m = factory().fit(X_train, y_train)
        probs = m.predict_proba(X_test)
        print(f"  {name:20s} | Test Acc: {accuracy(y_test, probs):.3f} | LogLoss: {log_loss(y_test, probs):.3f}")

    print("\n=== 2. Leaky In-Fold Stacking (Anti-Pattern) ===")
    leaky_w, leaky_tr_acc, leaky_te_acc = demonstrate_infold_leakage(
        factories, X_train, y_train, X_test, y_test
    )
    print(f"  In-Fold Train Acc: {leaky_tr_acc:.3f} (looks great, actually memorizing!)")
    print(f"  Test Acc:          {leaky_te_acc:.3f}")
    print(f"  Meta Weights:      {[round(w, 3) for w in leaky_w]}")

    print("\n=== 3. Proper 5-Fold Out-of-Fold (OOF) AutoML Stacker ===")
    oof_feats, test_feats, meta = build_oof_stacker(
        factories, X_train, y_train, X_test, n_splits=5
    )
    oof_acc = accuracy(y_train, meta.predict_proba(oof_feats))
    test_probs = meta.predict_proba(test_feats)
    print(f"  OOF CV Acc:        {oof_acc:.3f}")
    print(f"  Test Acc:          {accuracy(y_test, test_probs):.3f} | LogLoss: {log_loss(y_test, test_probs):.3f}")
    print(f"  Meta Weights:      {[round(w, 3) for w in meta.w]}")
