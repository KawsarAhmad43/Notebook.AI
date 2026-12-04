"""
Exercise 03.7.1: Clustering Algorithms From Scratch
===================================================
Complete the 3 TODO functions in zero-dependency pure Python, then run:
    python exercises/verify_ex_01.py
"""

import math
import random


def sq_dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kmeans_pp_init(X, k, seed=42):
    """
    Initialize k centroids using K-Means++ (D^2 weighted sampling):
      1. Pick centroids[0] uniformly at random from X using rng = random.Random(seed).
      2. For each remaining centroid 1..k-1:
           - For each point x in X, compute D(x)^2 = min_{c in centroids} sq_dist(x, c).
           - Sample the next centroid with probability proportional to D(x)^2.
    Return a list of k centroid lists.
    """
    # TODO: Implement K-Means++ initialization
    raise NotImplementedError


def dbscan_cluster(X, eps, min_samples):
    """
    Implement DBSCAN returning a list of integer labels of length len(X):
      - Noise points have label -1.
      - Clusters are labeled 0, 1, 2, ...
      - A point p is a core point if count(q in X : sq_dist(p, q) <= eps^2) >= min_samples.
    Hint: Use a queue (BFS) to expand density-reachable points from each core point.
    """
    # TODO: Implement DBSCAN
    raise NotImplementedError


def gmm_e_step_2d(X, weights, means, covs):
    """
    Compute the E-step responsibility matrix gamma (shape N x K) for a 2D GMM:
      gamma[n][k] = weights[k] * N(X[n] | means[k], covs[k]) / sum_j(weights[j] * N(X[n] | means[j], covs[j]))
    where each covs[k] is a 2x2 matrix [[a, b], [c, d]].
    Return (responsibilities, total_log_likelihood).
    """
    # TODO: Implement 2D Gaussian PDF and E-step responsibilities
    raise NotImplementedError
