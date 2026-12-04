"""
03.02 - Binary Logistic & Multiclass Softmax Regression (From Scratch)
Zero-dependency pure Python implementations using only `math` and `random`.
Includes numerical stability (Log-Sum-Exp), mini-batch GD, early stopping,
and finite-difference gradient verification.
"""

import math
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sigmoid(z):
    """Numerically stable sigmoid that avoids math.exp overflow for large negative z."""
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def softmax_row(logits):
    """Numerically stable softmax for a single logit vector via max subtraction."""
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def log_sum_exp(logits):
    """Numerically stable log(sum(exp(z_j))) = m + log(sum(exp(z_j - m)))."""
    m = max(logits)
    return m + math.log(sum(math.exp(z - m) for z in logits))


class BinaryLogisticRegression:
    """Binary classifier trained with mini-batch GD, L2 penalty, and early stopping."""

    def __init__(self, lr=0.1, epochs=300, batch_size=32, l2=1e-4, patience=20):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.patience = patience
        self.weights = []
        self.bias = 0.0

    def predict_proba(self, X):
        return [sigmoid(dot(row, self.weights) + self.bias) for row in X]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    @staticmethod
    def binary_cross_entropy(y_true, probs):
        eps = 1e-12
        n = len(y_true)
        total = 0.0
        for yt, p in zip(y_true, probs):
            p_clip = min(max(p, eps), 1.0 - eps)
            total -= yt * math.log(p_clip) + (1.0 - yt) * math.log(1.0 - p_clip)
        return total / n

    def fit(self, X, y, X_val=None, y_val=None, seed=42):
        rng = random.Random(seed)
        n = len(X)
        d = len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0

        best_val_loss = float("inf")
        best_weights = self.weights[:]
        best_bias = self.bias
        wait = 0

        indices = list(range(n))
        for _ in range(self.epochs):
            rng.shuffle(indices)
            for start in range(0, n, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                m = len(batch_idx)
                grad_w = [0.0] * d
                grad_b = 0.0

                for i in batch_idx:
                    p = sigmoid(dot(X[i], self.weights) + self.bias)
                    err = p - y[i]
                    grad_b += err
                    for j in range(d):
                        grad_w[j] += err * X[i][j]

                self.bias -= self.lr * (grad_b / m)
                for j in range(d):
                    reg = self.l2 * self.weights[j]
                    self.weights[j] -= self.lr * (grad_w[j] / m + reg)

            if X_val is not None and y_val is not None:
                val_loss = self.binary_cross_entropy(y_val, self.predict_proba(X_val))
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_weights = self.weights[:]
                    best_bias = self.bias
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        self.weights = best_weights
                        self.bias = best_bias
                        break
        return self


class SoftmaxRegression:
    """
    Multiclass Logistic (Softmax) Regression trained with mini-batch GD.
    W has shape (d, C), b has shape (C,).
    """

    def __init__(self, num_classes, lr=0.1, epochs=300, batch_size=32, l2=1e-4, patience=20):
        self.num_classes = num_classes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.patience = patience
        self.W = []  # shape (d, C)
        self.b = []  # shape (C,)

    def _logits(self, X):
        d = len(self.W)
        c = self.num_classes
        out = []
        for row in X:
            z = [
                sum(row[j] * self.W[j][k] for j in range(d)) + self.b[k]
                for k in range(c)
            ]
            out.append(z)
        return out

    def predict_proba(self, X):
        return [softmax_row(z) for z in self._logits(X)]

    def predict(self, X):
        probs = self.predict_proba(X)
        return [max(range(self.num_classes), key=lambda k: p[k]) for p in probs]

    def cross_entropy_loss(self, X, y):
        """Stable cross-entropy using log_sum_exp: -z_y + log_sum_exp(z)."""
        logits = self._logits(X)
        n = len(X)
        total = 0.0
        for z, yt in zip(logits, y):
            total += -z[yt] + log_sum_exp(z)
        data_loss = total / n
        reg_loss = 0.5 * self.l2 * sum(w * w for row in self.W for w in row)
        return data_loss + reg_loss

    def compute_gradients(self, X, y):
        """Analytical gradient: grad_W = X^T (P - Y_onehot) / N + l2 * W."""
        n = len(X)
        d = len(X[0])
        c = self.num_classes
        probs = self.predict_proba(X)

        grad_W = [[0.0] * c for _ in range(d)]
        grad_b = [0.0] * c

        for i in range(n):
            for k in range(c):
                err = probs[i][k] - (1.0 if y[i] == k else 0.0)
                grad_b[k] += err / n
                for j in range(d):
                    grad_W[j][k] += (X[i][j] * err) / n

        for j in range(d):
            for k in range(c):
                grad_W[j][k] += self.l2 * self.W[j][k]
        return grad_W, grad_b

    def fit(self, X, y, X_val=None, y_val=None, seed=42):
        rng = random.Random(seed)
        n = len(X)
        d = len(X[0])
        c = self.num_classes
        self.W = [[0.0] * c for _ in range(d)]
        self.b = [0.0] * c

        best_val_loss = float("inf")
        best_W = [row[:] for row in self.W]
        best_b = self.b[:]
        wait = 0

        indices = list(range(n))
        for _ in range(self.epochs):
            rng.shuffle(indices)
            for start in range(0, n, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                Xb = [X[i] for i in batch_idx]
                yb = [y[i] for i in batch_idx]
                grad_W, grad_b = self.compute_gradients(Xb, yb)

                for k in range(c):
                    self.b[k] -= self.lr * grad_b[k]
                for j in range(d):
                    for k in range(c):
                        self.W[j][k] -= self.lr * grad_W[j][k]

            if X_val is not None and y_val is not None:
                val_loss = self.cross_entropy_loss(X_val, y_val)
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_W = [row[:] for row in self.W]
                    best_b = self.b[:]
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        self.W = best_W
                        self.b = best_b
                        break
        return self


def finite_diff_grad_check(model, X, y, eps=1e-5):
    """Compare analytical gradient against centered finite differences."""
    grad_W, grad_b = model.compute_gradients(X, y)
    max_err = 0.0
    for j in range(len(model.W)):
        for k in range(model.num_classes):
            orig = model.W[j][k]
            model.W[j][k] = orig + eps
            loss_plus = model.cross_entropy_loss(X, y)
            model.W[j][k] = orig - eps
            loss_minus = model.cross_entropy_loss(X, y)
            model.W[j][k] = orig
            num_grad = (loss_plus - loss_minus) / (2 * eps)
            max_err = max(max_err, abs(num_grad - grad_W[j][k]))
    return max_err


if __name__ == "__main__":
    random.seed(42)

    print("=== 1. Numerical Stability Check ===")
    huge_logits = [1000.0, 1001.0, 999.0]
    print("Stable softmax([1000, 1001, 999]):", [round(p, 4) for p in softmax_row(huge_logits)])

    print("\n=== 2. Binary Logistic Regression ===")
    X_bin, y_bin = [], []
    for _ in range(200):
        c = random.randint(0, 1)
        cx, cy = (-1.5, -1.5) if c == 0 else (1.5, 1.5)
        X_bin.append([cx + random.gauss(0, 0.8), cy + random.gauss(0, 0.8)])
        y_bin.append(c)

    split = 150
    bin_model = BinaryLogisticRegression(lr=0.1, epochs=200).fit(
        X_bin[:split], y_bin[:split], X_bin[split:], y_bin[split:]
    )
    preds_bin = bin_model.predict(X_bin[split:])
    acc_bin = sum(p == yt for p, yt in zip(preds_bin, y_bin[split:])) / (len(y_bin) - split)
    print(f"Binary Test Accuracy: {acc_bin * 100:.1f}%")

    print("\n=== 3. Multiclass Softmax Regression + Gradient Check ===")
    centers = [(-2.0, -1.5), (2.0, -1.5), (0.0, 2.0)]
    X_mc, y_mc = [], []
    for _ in range(240):
        c = random.randint(0, 2)
        cx, cy = centers[c]
        X_mc.append([cx + random.gauss(0, 0.7), cy + random.gauss(0, 0.7)])
        y_mc.append(c)

    sm = SoftmaxRegression(num_classes=3, lr=0.15, epochs=250)
    # Initialize small weights for gradient check before training
    sm.W = [[0.1, -0.2, 0.05], [-0.1, 0.15, 0.2]]
    sm.b = [0.0, 0.0, 0.0]
    grad_err = finite_diff_grad_check(sm, X_mc[:20], y_mc[:20])
    print(f"Max finite-difference gradient error: {grad_err:.2e}")

    sm.fit(X_mc[:180], y_mc[:180], X_mc[180:], y_mc[180:])
    preds_mc = sm.predict(X_mc[180:])
    acc_mc = sum(p == yt for p, yt in zip(preds_mc, y_mc[180:])) / 60
    print(f"Multiclass Softmax Test Accuracy: {acc_mc * 100:.1f}%")
