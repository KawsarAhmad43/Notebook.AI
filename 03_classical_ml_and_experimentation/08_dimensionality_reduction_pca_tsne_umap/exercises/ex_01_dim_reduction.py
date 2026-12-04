"""
Exercise 03.8.1: PCA, Fisher LDA & t-SNE Affinities From Scratch
================================================================
Complete the 3 TODO functions in zero-dependency pure Python, then run:
    python exercises/verify_ex_01.py
"""

import math
import random


def pca_fit_transform(X, n_components=2, n_iters=80, seed=42):
    """
    Implement PCA via covariance + power iteration + Hotelling deflation:
      1. Center X by subtracting feature means.
      2. Compute D x D covariance matrix C = (1 / (N - 1)) * X_c^T X_c.
      3. Find top n_components eigenvectors via power iteration + deflation.
      4. Project X_c onto the components: Z = X_c @ V_k^T.
      5. Reconstruct X_hat = Z @ V_k + mean, and compute reconstruction MSE.
    Return (Z, components, reconstruction_mse).
    """
    # TODO: Implement PCA fit_transform and reconstruction MSE
    raise NotImplementedError


def fisher_lda_1d(X, y):
    """
    Compute the 1D Fisher LDA projection vector w for binary classes (0 and 1):
      w proportional to S_W^-1 (mu_1 - mu_0)
    where S_W = sum_{c in {0,1}} sum_{x in c} (x - mu_c)(x - mu_c)^T + 1e-4 * I.
    Normalize w to unit L2 norm and return (w, projected_1d_list).
    Hint: Use Gauss-Jordan or a helper to invert S_W.
    """
    # TODO: Implement 1D Fisher LDA
    raise NotImplementedError


def student_t_q_matrix(Y):
    """
    Given 2D embedding coordinates Y (shape N x 2), compute the symmetric
    t-SNE Student-t affinity matrix Q (shape N x N) with zeros on the diagonal:
      num_ij = 1 / (1 + ||y_i - y_j||^2)  for i != j, else 0
      Q_ij = num_ij / sum_{a != b} num_ab
    Return Q (N x N list of lists).
    """
    # TODO: Implement Student-t Q matrix
    raise NotImplementedError
