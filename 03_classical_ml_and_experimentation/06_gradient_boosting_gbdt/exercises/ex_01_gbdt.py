"""
Exercise 03.6.1: Build a 2nd-Order GBDT From Scratch
====================================================
Complete the 4 TODO functions below in zero-dependency pure Python, then run:
    python exercises/verify_ex_01.py
"""

import math


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def compute_optimal_leaf_weight(G, H, reg_lambda):
    """
    Compute the optimal 2nd-order leaf weight:
        w* = -G / (H + reg_lambda)
    Hint: Return a float.
    """
    # TODO: Implement optimal leaf weight
    raise NotImplementedError


def compute_split_gain(G_L, H_L, G_R, H_R, reg_lambda, gamma):
    """
    Compute the XGBoost split gain:
        G_total = G_L + G_R, H_total = H_L + H_R
        Gain = 0.5 * (G_L^2/(H_L + lam) + G_R^2/(H_R + lam) - G_total^2/(H_total + lam)) - gamma
    Hint: Notice the 0.5 factor and subtracting gamma at the end.
    """
    # TODO: Implement split gain
    raise NotImplementedError


def compute_logloss_grad_hess(y_true, raw_preds):
    """
    For binary cross-entropy with raw logit predictions:
        p_i = sigmoid(raw_preds[i])
        g_i = p_i - y_true[i]
        h_i = max(p_i * (1 - p_i), 1e-16)
    Return (g_list, h_list).
    """
    # TODO: Implement gradient and hessian lists
    raise NotImplementedError


def train_and_evaluate_stump_gbdt(X_train, y_train, X_val, y_val, n_rounds=20, lr=0.2, reg_lambda=1.0):
    """
    Train a depth-1 (decision stump) 2nd-order GBDT for MSE loss:
      - Initialize base_score = mean(y_train)
      - Start raw_train = [base_score] * len(X_train), raw_val = [base_score] * len(X_val)
      - In each round:
          1. Compute MSE gradients g_i = raw_train[i] - y_train[i], h_i = 1.0
          2. Search every feature f and every unique value in X_train[:, f] as threshold
             to find the split maximizing compute_split_gain(G_L, H_L, G_R, H_R, reg_lambda, gamma=0.0).
          3. Compute left and right leaf weights using compute_optimal_leaf_weight.
          4. Update raw_train and raw_val by adding lr * leaf_weight.
          5. Record train MSE and val MSE: sum((yp - yt)^2) / N.
    Return (train_mse_history, val_mse_history).
    """
    # TODO: Implement the boosting loop for depth-1 stumps
    raise NotImplementedError
