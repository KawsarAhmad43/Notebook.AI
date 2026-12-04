"""
Exercise 03.9.1: Semi-Supervised Learning From Scratch
======================================================
Complete the 2 TODO functions below in zero-dependency pure Python, then run:
    python exercises/verify_ex_01.py
"""

import math


def sq_dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def build_rbf_transition_matrix(X, gamma):
    """
    Build the row-normalized N x N transition matrix T:
      W_ij = exp(-gamma * sq_dist(X[i], X[j]))
      T_ij = W_ij / sum_k(W_ik)
    Return T (N x N list of lists).
    """
    # TODO: Implement RBF similarity + row normalization
    raise NotImplementedError


def label_propagation_diffuse(X_all, y_all, gamma=10.0, alpha=0.9, max_iter=80, tol=1e-5):
    """
    Run Graph Label Propagation for binary labels {0, 1} with -1 for unlabeled:
      1. Build T = build_rbf_transition_matrix(X_all, gamma).
      2. Build Y0 (N x 2): [1.0, 0.0] for y==0, [0.0, 1.0] for y==1, [0.0, 0.0] for y==-1.
      3. Iterate Y_next[i] = Y0[i] if labeled else alpha * (T[i] @ Y) + (1 - alpha) * Y0[i].
      4. Stop when max absolute change < tol or max_iter reached.
    Return predicted integer labels [0 or 1, ...] of length N.
    """
    # TODO: Implement clamped iterative diffusion
    raise NotImplementedError
