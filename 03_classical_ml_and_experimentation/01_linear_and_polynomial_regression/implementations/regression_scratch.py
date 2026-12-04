"""
03.01 - Linear, Polynomial, Ridge, Lasso & ElasticNet Regression (From Scratch)
Zero-dependency pure Python implementations using only `math` and `random`.
"""

import math
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def transpose(M):
    if not M:
        return []
    rows, cols = len(M), len(M[0])
    return [[M[r][c] for r in range(rows)] for c in range(cols)]


def matmul(A, B):
    rows_a, cols_a = len(A), len(A[0])
    cols_b = len(B[0])
    B_T = transpose(B)
    return [[dot(A[i], B_T[j]) for j in range(cols_b)] for i in range(rows_a)]


def matvec(A, v):
    return [dot(row, v) for row in A]


def mse_loss(y_true, y_pred):
    n = len(y_true)
    return sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / n


def r2_score(y_true, y_pred):
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    ss_tot = sum((yt - mean_y) ** 2 for yt in y_true)
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0


class StandardScaler:
    """Zero-mean, unit-variance feature scaler. Always fit on train only."""

    def __init__(self):
        self.means = []
        self.stds = []

    def fit(self, X):
        n = len(X)
        d = len(X[0])
        self.means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        self.stds = []
        for j in range(d):
            var = sum((X[i][j] - self.means[j]) ** 2 for i in range(n)) / n
            std = math.sqrt(var)
            self.stds.append(std if std > 1e-12 else 1.0)
        return self

    def transform(self, X):
        return [
            [(row[j] - self.means[j]) / self.stds[j] for j in range(len(row))]
            for row in X
        ]

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class PolynomialFeatures:
    """Expands a 1D or multi-feature matrix up to `degree` (without bias column)."""

    def __init__(self, degree=2):
        self.degree = degree

    def transform(self, X):
        # For clarity and generality, generate all monomial combinations with replacement
        out = []
        for row in X:
            d = len(row)
            feats = []
            # Iterative generation of exponent tuples summing to 1..degree
            def _gen(idx, remaining_deg, current_prod):
                if idx == d - 1:
                    feats.append(current_prod * (row[idx] ** remaining_deg))
                    return
                for p in range(remaining_deg + 1):
                    _gen(idx + 1, remaining_deg - p, current_prod * (row[idx] ** p))

            for deg in range(1, self.degree + 1):
                _gen(0, deg, 1.0)
            out.append(feats)
        return out


def _solve_linear_system(A, b):
    """Gaussian elimination with partial pivoting to solve A * x = b."""
    n = len(A)
    # Build augmented matrix [A | b]
    M = [A[i][:] + [b[i]] for i in range(n)]

    for col in range(n):
        # Find pivot row with largest absolute value in this column
        pivot_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot_row] = M[pivot_row], M[col]

        pivot = M[col][col]
        if abs(pivot) < 1e-12:
            raise ValueError("Singular matrix encountered; add Ridge penalty or drop collinear features.")

        # Eliminate below
        for r in range(col + 1, n):
            factor = M[r][col] / pivot
            for c in range(col, n + 1):
                M[r][c] -= factor * M[col][c]

    # Back-substitution
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        rhs = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = rhs / M[r][r]
    return x


class OLSNormalEquation:
    """Exact closed-form solution: theta = (X^T X)^(-1) X^T y."""

    def __init__(self, ridge_eps=0.0):
        self.ridge_eps = ridge_eps
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        # Prepend 1.0 for bias so we solve for [bias, w_1, ..., w_d] together
        X_aug = [[1.0] + row for row in X]
        X_T = transpose(X_aug)
        XtX = matmul(X_T, X_aug)
        # Optional tiny ridge on weights (never penalize bias at index 0)
        if self.ridge_eps > 0.0:
            for j in range(1, d + 1):
                XtX[j][j] += self.ridge_eps
        Xty = matvec(X_T, y)
        theta = _solve_linear_system(XtX, Xty)
        self.bias = theta[0]
        self.weights = theta[1:]
        return self

    def predict(self, X):
        return [dot(row, self.weights) + self.bias for row in X]


class LinearRegressionGD:
    """Linear Regression trained with full-batch Gradient Descent."""

    def __init__(self, lr=0.05, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.weights = []
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.epochs):
            preds = [dot(row, self.weights) + self.bias for row in X]
            errors = [p - yt for p, yt in zip(preds, y)]
            loss = sum(e * e for e in errors) / (2 * n)
            self.loss_history.append(loss)

            grad_b = sum(errors) / n
            grad_w = [
                sum(errors[i] * X[i][j] for i in range(n)) / n
                for j in range(d)
            ]

            self.bias -= self.lr * grad_b
            for j in range(d):
                self.weights[j] -= self.lr * grad_w[j]
        return self

    def predict(self, X):
        return [dot(row, self.weights) + self.bias for row in X]


class RidgeRegression:
    """
    L2-regularized regression:
    L = (1 / 2N) ||Xw + b - y||_2^2 + (alpha / 2) ||w||_2^2
    Solved analytically via (X^T X + N * alpha * I)^(-1) X^T y (bias unpenalized).
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        n = len(X)
        model = OLSNormalEquation(ridge_eps=n * self.alpha)
        model.fit(X, y)
        self.weights = model.weights
        self.bias = model.bias
        return self

    def predict(self, X):
        return [dot(row, self.weights) + self.bias for row in X]


def _soft_threshold(rho, lam):
    """Proximal operator for L1 norm: shrinks toward 0 and snaps small values to exact 0."""
    if rho < -lam:
        return rho + lam
    if rho > lam:
        return rho - lam
    return 0.0


class LassoCoordinateDescent:
    """
    L1-regularized regression via Coordinate Descent:
    L = (1 / 2N) ||Xw + b - y||_2^2 + alpha * ||w||_1
    """

    def __init__(self, alpha=0.1, max_iter=1000, tol=1e-6):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        self.weights = [0.0] * d
        self.bias = sum(y) / n

        # Precompute column squared norms: (1/N) * sum_i X[i][j]^2
        col_sq = [sum(X[i][j] ** 2 for i in range(n)) / n for j in range(d)]

        for _ in range(self.max_iter):
            max_change = 0.0
            # Update bias (unpenalized)
            preds = [dot(row, self.weights) + self.bias for row in X]
            residual = [y[i] - preds[i] for i in range(n)]
            bias_shift = sum(residual) / n
            self.bias += bias_shift

            # Update each coordinate w_j one at a time
            for j in range(d):
                if col_sq[j] < 1e-12:
                    continue
                old_wj = self.weights[j]
                # Partial residual excluding feature j
                rho_j = 0.0
                for i in range(n):
                    pred_without_j = (
                        dot(X[i], self.weights) - old_wj * X[i][j] + self.bias
                    )
                    rho_j += X[i][j] * (y[i] - pred_without_j)
                rho_j /= n

                new_wj = _soft_threshold(rho_j, self.alpha) / col_sq[j]
                self.weights[j] = new_wj
                max_change = max(max_change, abs(new_wj - old_wj))

            if max_change < self.tol:
                break
        return self

    def predict(self, X):
        return [dot(row, self.weights) + self.bias for row in X]


class ElasticNetCoordinateDescent:
    """
    Combined L1 + L2 regression via Coordinate Descent:
    L = (1 / 2N) ||Xw + b - y||_2^2 + alpha * (l1_ratio * ||w||_1 + 0.5 * (1 - l1_ratio) * ||w||_2^2)
    """

    def __init__(self, alpha=0.1, l1_ratio=0.5, max_iter=1000, tol=1e-6):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        self.weights = [0.0] * d
        self.bias = sum(y) / n

        l1_pen = self.alpha * self.l1_ratio
        l2_pen = self.alpha * (1.0 - self.l1_ratio)
        col_sq = [sum(X[i][j] ** 2 for i in range(n)) / n for j in range(d)]

        for _ in range(self.max_iter):
            max_change = 0.0
            preds = [dot(row, self.weights) + self.bias for row in X]
            self.bias += sum(y[i] - preds[i] for i in range(n)) / n

            for j in range(d):
                denom = col_sq[j] + l2_pen
                if denom < 1e-12:
                    continue
                old_wj = self.weights[j]
                rho_j = 0.0
                for i in range(n):
                    pred_without_j = (
                        dot(X[i], self.weights) - old_wj * X[i][j] + self.bias
                    )
                    rho_j += X[i][j] * (y[i] - pred_without_j)
                rho_j /= n

                new_wj = _soft_threshold(rho_j, l1_pen) / denom
                self.weights[j] = new_wj
                max_change = max(max_change, abs(new_wj - old_wj))

            if max_change < self.tol:
                break
        return self

    def predict(self, X):
        return [dot(row, self.weights) + self.bias for row in X]


if __name__ == "__main__":
    random.seed(42)

    print("=== 1. OLS Normal Equation vs Gradient Descent ===")
    # True relationship: y = 3.0 * x1 - 2.0 * x2 + 5.0 + noise
    X_raw = [[random.uniform(-2, 2), random.uniform(-2, 2)] for _ in range(120)]
    y_raw = [3.0 * r[0] - 2.0 * r[1] + 5.0 + random.gauss(0, 0.2) for r in X_raw]

    ols = OLSNormalEquation().fit(X_raw, y_raw)
    gd = LinearRegressionGD(lr=0.1, epochs=300).fit(X_raw, y_raw)
    print(f"OLS weights: {[round(w, 3) for w in ols.weights]}, bias: {ols.bias:.3f}")
    print(f"GD  weights: {[round(w, 3) for w in gd.weights]}, bias: {gd.bias:.3f}")

    print("\n=== 2. Polynomial Overfitting Demo (Degree 1 vs 2 vs 9) ===")
    # True curve: y = 1.5 * x^2 - 0.8 * x + 1.0
    xs = [[-1.0 + 2.0 * i / 19.0] for i in range(20)]
    ys = [1.5 * (x[0] ** 2) - 0.8 * x[0] + 1.0 + random.gauss(0, 0.15) for x in xs]
    x_test = [[-0.95 + 1.9 * i / 19.0] for i in range(20)]
    y_test = [1.5 * (x[0] ** 2) - 0.8 * x[0] + 1.0 for x in x_test]

    for deg in (1, 2, 9):
        poly = PolynomialFeatures(degree=deg)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(poly.transform(xs))
        X_te = scaler.transform(poly.transform(x_test))
        m = OLSNormalEquation(ridge_eps=1e-9).fit(X_tr, ys)
        tr_mse = mse_loss(ys, m.predict(X_tr))
        te_mse = mse_loss(y_test, m.predict(X_te))
        print(f"Degree {deg}: train MSE = {tr_mse:.4f}, test MSE = {te_mse:.4f}")

    print("\n=== 3. Ridge vs Lasso vs ElasticNet Feature Selection ===")
    # 2 informative features + 4 pure-noise features
    X_sparse = [[random.gauss(0, 1) for _ in range(6)] for _ in range(150)]
    y_sparse = [
        4.0 * row[0] - 2.5 * row[1] + random.gauss(0, 0.3)
        for row in X_sparse
    ]
    scaler_sp = StandardScaler()
    X_sp_scaled = scaler_sp.fit_transform(X_sparse)

    ridge = RidgeRegression(alpha=0.5).fit(X_sp_scaled, y_sparse)
    lasso = LassoCoordinateDescent(alpha=0.35).fit(X_sp_scaled, y_sparse)
    enet = ElasticNetCoordinateDescent(alpha=0.35, l1_ratio=0.7).fit(X_sp_scaled, y_sparse)

    print("True signal features: index 0 (+4.0) and index 1 (-2.5); indices 2..5 are noise")
    print("Ridge weights:     ", [round(w, 3) for w in ridge.weights])
    print("Lasso weights:     ", [round(w, 3) for w in lasso.weights])
    print("ElasticNet weights:", [round(w, 3) for w in enet.weights])
