"""
Exercise 03.1.1: Build StandardScaler, RidgeRegression, and LassoCoordinateDescent from scratch.

Complete every TODO below, then run:
    python exercises/verify_ex_01.py
"""

import math


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class StandardScaler:
    def __init__(self):
        self.means = []
        self.stds = []

    def fit(self, X):
        # TODO 1: Compute column-wise mean and population std (divide by N).
        # Hint: If a column has std < 1e-12, store 1.0 to avoid ZeroDivisionError.
        raise NotImplementedError("Implement StandardScaler.fit")

    def transform(self, X):
        # TODO 2: Return scaled rows: (row[j] - self.means[j]) / self.stds[j].
        raise NotImplementedError("Implement StandardScaler.transform")

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def soft_threshold(rho, lam):
    # TODO 3: Implement the L1 soft-thresholding operator:
    #   if rho < -lam: return rho + lam
    #   if rho >  lam: return rho - lam
    #   else: return 0.0
    raise NotImplementedError("Implement soft_threshold")


class RidgeRegression:
    """L2 regression solved via Gradient Descent or Normal Equation."""

    def __init__(self, alpha=1.0, lr=0.05, epochs=800):
        self.alpha = alpha
        self.lr = lr
        self.epochs = epochs
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        # TODO 4: Minimize L = (1/2N) sum((Xw + b - y)^2) + (alpha/2) sum(w^2)
        # Hint:
        #   grad_b = sum(err) / N  (bias is NOT regularized!)
        #   grad_w[j] = sum(err[i] * X[i][j]) / N + self.alpha * self.weights[j]
        raise NotImplementedError("Implement RidgeRegression.fit")

    def predict(self, X):
        return [dot(row, self.weights) + self.bias for row in X]


class LassoCoordinateDescent:
    """L1 regression via Coordinate Descent."""

    def __init__(self, alpha=0.3, max_iter=500, tol=1e-6):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        # TODO 5: Implement coordinate descent for Lasso:
        #   1. Initialize weights = [0.0]*d, bias = mean(y)
        #   2. Precompute col_sq[j] = sum(X[i][j]**2) / N
        #   3. In each iteration:
        #      - Update bias using mean residual
        #      - For each j: compute rho_j = (1/N) * sum_i X[i][j] * (y[i] - pred_without_j)
        #      - Update weights[j] = soft_threshold(rho_j, self.alpha) / col_sq[j]
        #      - Stop early if max weight change < self.tol
        raise NotImplementedError("Implement LassoCoordinateDescent.fit")

    def predict(self, X):
        return [dot(row, self.weights) + self.bias for row in X]
