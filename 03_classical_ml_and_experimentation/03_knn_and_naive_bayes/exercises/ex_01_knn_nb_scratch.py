"""
Exercise 03.3.1: Implement k-NN Classifier and log-space Multinomial Naive Bayes
with Laplace smoothing from scratch.

Complete every TODO below, then run:
    python exercises/verify_ex_01.py
"""

import math
from collections import Counter


def euclidean_distance(a, b):
    # TODO 1: Return sqrt(sum((x - y)^2))
    raise NotImplementedError("Implement euclidean_distance")


class KNNClassifier:
    def __init__(self, k=3):
        self.k = k
        self.X_train = []
        self.y_train = []

    def fit(self, X, y):
        self.X_train = [row[:] for row in X]
        self.y_train = list(y)
        return self

    def predict(self, X):
        # TODO 2: For each test point x in X:
        #   1. Compute euclidean_distance(x, x_tr) for every training point
        #   2. Sort by distance and take the top self.k neighbors
        #   3. Return the majority label (Counter(...).most_common(1)[0][0])
        raise NotImplementedError("Implement KNNClassifier.predict")


class MultinomialNaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = []
        self.log_priors = {}
        self.log_feature_probs = {}

    def fit(self, X, y):
        # TODO 3: Fit class log-priors and Laplace-smoothed log-likelihoods:
        #   n = len(X), d = len(X[0])
        #   For each class c:
        #     - log_priors[c] = math.log(count(y == c) / n)
        #     - feature_counts[j] = sum of X[i][j] for rows in class c
        #     - denom = sum(feature_counts) + self.alpha * d
        #     - log_feature_probs[c][j] = math.log((feature_counts[j] + self.alpha) / denom)
        raise NotImplementedError("Implement MultinomialNaiveBayes.fit")

    def predict(self, X):
        # TODO 4: For each document x in X, pick class c maximizing:
        #   self.log_priors[c] + sum_j(x[j] * self.log_feature_probs[c][j])
        raise NotImplementedError("Implement MultinomialNaiveBayes.predict")
