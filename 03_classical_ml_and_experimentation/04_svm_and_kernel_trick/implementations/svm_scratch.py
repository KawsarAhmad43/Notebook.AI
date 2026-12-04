"""
03.04 - Support Vector Machines: Primal Hinge & Dual Kernel SVM (From Scratch)
Zero-dependency pure Python implementations using only `math` and `random`.
"""

import math
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sq_dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def linear_kernel(x, z):
    return dot(x, z)


def poly_kernel(x, z, degree=3, coef0=1.0):
    return (dot(x, z) + coef0) ** degree


def rbf_kernel(x, z, gamma=1.0):
    return math.exp(-gamma * sq_dist(x, z))


class PrimalHingeSVM:
    """
    Linear Soft-Margin SVM trained in the Primal via Subgradient Descent.
    Labels must be {-1, +1} (automatically converted from {0, 1} if needed).
    Objective: (lam / 2) ||w||^2 + (1 / N) sum_i max(0, 1 - y_i (w . x_i + b))
    """

    def __init__(self, lam=0.01, lr=0.05, epochs=500):
        self.lam = lam
        self.lr = lr
        self.epochs = epochs
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        # Map {0, 1} -> {-1, +1} if needed
        y_signed = [-1 if v <= 0 else 1 for v in y]
        n = len(X)
        d = len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0

        for epoch in range(1, self.epochs + 1):
            step_lr = self.lr / (1.0 + 0.01 * epoch)
            grad_w = [self.lam * w for w in self.weights]
            grad_b = 0.0

            for xi, yi in zip(X, y_signed):
                margin = yi * (dot(xi, self.weights) + self.bias)
                if margin < 1.0:
                    # Margin violated or inside street: hinge subgradient is active
                    for j in range(d):
                        grad_w[j] -= (yi * xi[j]) / n
                    grad_b -= yi / n

            for j in range(d):
                self.weights[j] -= step_lr * grad_w[j]
            self.bias -= step_lr * grad_b
        return self

    def decision_function(self, X):
        return [dot(row, self.weights) + self.bias for row in X]

    def predict(self, X):
        return [1 if score >= 0.0 else 0 for score in self.decision_function(X)]


class DualKernelSVM:
    """
    Dual Soft-Margin Kernel SVM solved with Simplified SMO (Sequential Minimal Optimization).
    Solves: max_alpha sum_i alpha_i - 0.5 sum_i sum_j alpha_i alpha_j y_i y_j K(x_i, x_j)
            subject to 0 <= alpha_i <= C, sum_i alpha_i y_i = 0.
    """

    def __init__(self, C=1.0, kernel="rbf", gamma=1.0, degree=3, tol=1e-3, max_passes=25):
        self.C = C
        self.kernel_name = kernel
        self.gamma = gamma
        self.degree = degree
        self.tol = tol
        self.max_passes = max_passes

        self.alphas = []
        self.b = 0.0
        self.sv_X = []
        self.sv_y = []
        self.sv_alphas = []

    def _kernel(self, x, z):
        if self.kernel_name == "linear":
            return linear_kernel(x, z)
        if self.kernel_name == "poly":
            return poly_kernel(x, z, degree=self.degree)
        if self.kernel_name == "rbf":
            return rbf_kernel(x, z, gamma=self.gamma)
        raise ValueError(f"Unknown kernel: {self.kernel_name}")

    def fit(self, X, y, seed=42):
        rng = random.Random(seed)
        y_signed = [-1.0 if v <= 0 else 1.0 for v in y]
        n = len(X)
        alphas = [0.0] * n
        b = 0.0

        # Precompute N x N kernel matrix (Gram matrix)
        K = [[self._kernel(X[i], X[j]) for j in range(n)] for i in range(n)]

        def _f(idx):
            return sum(alphas[m] * y_signed[m] * K[m][idx] for m in range(n)) + b

        passes = 0
        while passes < self.max_passes:
            num_changed = 0
            for i in range(n):
                E_i = _f(i) - y_signed[i]
                # Check KKT violation
                if (y_signed[i] * E_i < -self.tol and alphas[i] < self.C) or (
                    y_signed[i] * E_i > self.tol and alphas[i] > 0.0
                ):
                    # Pick random j != i
                    j = rng.randrange(n - 1)
                    if j >= i:
                        j += 1
                    E_j = _f(j) - y_signed[j]

                    alpha_i_old = alphas[i]
                    alpha_j_old = alphas[j]

                    # Compute box bounds L, H for alpha_j
                    if y_signed[i] != y_signed[j]:
                        L = max(0.0, alpha_j_old - alpha_i_old)
                        H = min(self.C, self.C + alpha_j_old - alpha_i_old)
                    else:
                        L = max(0.0, alpha_i_old + alpha_j_old - self.C)
                        H = min(self.C, alpha_i_old + alpha_j_old)
                    if L == H:
                        continue

                    eta = 2.0 * K[i][j] - K[i][i] - K[j][j]
                    if eta >= 0.0:
                        continue

                    # Update and clip alpha_j
                    alphas[j] -= y_signed[j] * (E_i - E_j) / eta
                    alphas[j] = min(H, max(L, alphas[j]))
                    if abs(alphas[j] - alpha_j_old) < 1e-5:
                        continue

                    # Update alpha_i to preserve sum(alpha * y) = 0
                    alphas[i] += y_signed[i] * y_signed[j] * (alpha_j_old - alphas[j])

                    # Update bias b
                    b1 = (
                        b
                        - E_i
                        - y_signed[i] * (alphas[i] - alpha_i_old) * K[i][i]
                        - y_signed[j] * (alphas[j] - alpha_j_old) * K[i][j]
                    )
                    b2 = (
                        b
                        - E_j
                        - y_signed[i] * (alphas[i] - alpha_i_old) * K[i][j]
                        - y_signed[j] * (alphas[j] - alpha_j_old) * K[j][j]
                    )
                    if 0.0 < alphas[i] < self.C:
                        b = b1
                    elif 0.0 < alphas[j] < self.C:
                        b = b2
                    else:
                        b = 0.5 * (b1 + b2)

                    num_changed += 1

            passes = passes + 1 if num_changed == 0 else 0

        self.alphas = alphas
        self.b = b
        # Keep only Support Vectors (non-zero alpha_i)
        sv_idx = [i for i, a in enumerate(alphas) if a > 1e-6]
        self.sv_X = [X[i] for i in sv_idx]
        self.sv_y = [y_signed[i] for i in sv_idx]
        self.sv_alphas = [alphas[i] for i in sv_idx]
        return self

    def decision_function(self, X):
        scores = []
        for row in X:
            s = (
                sum(
                    a * yk * self._kernel(sv, row)
                    for a, yk, sv in zip(self.sv_alphas, self.sv_y, self.sv_X)
                )
                + self.b
            )
            scores.append(s)
        return scores

    def predict(self, X):
        return [1 if s >= 0.0 else 0 for s in self.decision_function(X)]


def make_concentric_circles(n_samples=120, seed=42):
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n_samples):
        label = i % 2
        radius = 0.5 if label == 0 else 1.8
        angle = rng.uniform(0.0, 2.0 * math.pi)
        r = radius + rng.gauss(0.0, 0.12)
        X.append([r * math.cos(angle), r * math.sin(angle)])
        y.append(label)
    return X, y


if __name__ == "__main__":
    print("=== Concentric Circles: Primal Linear SVM vs Dual RBF Kernel SVM ===")
    X, y = make_concentric_circles(n_samples=140, seed=42)
    X_tr, y_tr = X[:100], y[:100]
    X_te, y_te = X[100:], y[100:]

    linear_svm = PrimalHingeSVM(lam=0.01, lr=0.1, epochs=400).fit(X_tr, y_tr)
    lin_acc = sum(p == yt for p, yt in zip(linear_svm.predict(X_te), y_te)) / len(y_te)

    rbf_svm = DualKernelSVM(C=2.0, kernel="rbf", gamma=1.0, max_passes=25).fit(X_tr, y_tr)
    rbf_acc = sum(p == yt for p, yt in zip(rbf_svm.predict(X_te), y_te)) / len(y_te)

    print(f"Primal Linear SVM Accuracy: {lin_acc * 100:.1f}% (cannot bend around inner circle)")
    print(
        f"Dual RBF Kernel SVM Accuracy: {rbf_acc * 100:.1f}% "
        f"(Support Vectors: {len(rbf_svm.sv_alphas)}/{len(X_tr)})"
    )
