"""
Exercise 03.2.1: Implement numerically stable Softmax Regression from scratch
and verify gradients with finite differences.

Complete every TODO below, then run:
    python exercises/verify_ex_01.py
"""

import math
import random


def softmax_row(logits):
    # TODO 1: Subtract max(logits) before calling math.exp so huge logits never overflow!
    # Return a list of probabilities summing to 1.0.
    raise NotImplementedError("Implement stable softmax_row")


def log_sum_exp(logits):
    # TODO 2: Compute m + math.log(sum(math.exp(z - m) for z in logits)) where m = max(logits).
    raise NotImplementedError("Implement log_sum_exp")


class SoftmaxRegression:
    def __init__(self, num_classes, lr=0.1, epochs=250, l2=1e-4):
        self.num_classes = num_classes
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.W = []  # shape (d, C)
        self.b = []  # shape (C,)

    def _logits(self, X):
        d = len(self.W)
        c = self.num_classes
        return [
            [sum(row[j] * self.W[j][k] for j in range(d)) + self.b[k] for k in range(c)]
            for row in X
        ]

    def predict_proba(self, X):
        return [softmax_row(z) for z in self._logits(X)]

    def predict(self, X):
        return [max(range(self.num_classes), key=lambda k: p[k]) for p in self.predict_proba(X)]

    def cross_entropy_loss(self, X, y):
        # TODO 3: Compute average (-z[yt] + log_sum_exp(z)) over all samples,
        # plus 0.5 * self.l2 * sum(w^2 for all weights in self.W).
        raise NotImplementedError("Implement cross_entropy_loss")

    def compute_gradients(self, X, y):
        # TODO 4: Compute analytical gradients:
        #   probs = self.predict_proba(X)
        #   err[i][k] = probs[i][k] - (1.0 if y[i] == k else 0.0)
        #   grad_b[k] = mean_i(err[i][k])
        #   grad_W[j][k] = mean_i(X[i][j] * err[i][k]) + self.l2 * self.W[j][k]
        # Return (grad_W, grad_b).
        raise NotImplementedError("Implement compute_gradients")

    def fit(self, X, y):
        d = len(X[0])
        c = self.num_classes
        self.W = [[0.0] * c for _ in range(d)]
        self.b = [0.0] * c

        for _ in range(self.epochs):
            grad_W, grad_b = self.compute_gradients(X, y)
            for k in range(c):
                self.b[k] -= self.lr * grad_b[k]
            for j in range(d):
                for k in range(c):
                    self.W[j][k] -= self.lr * grad_W[j][k]
        return self
