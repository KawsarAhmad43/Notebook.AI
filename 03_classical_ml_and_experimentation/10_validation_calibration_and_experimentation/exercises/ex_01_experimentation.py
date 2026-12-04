"""
Exercise 03.10.1: Calibration (ECE + Platt) & Multi-Armed Bandits
=================================================================
Complete the 3 TODO items below in zero-dependency pure Python, then run:
    python exercises/verify_ex_01.py
"""

import math
import random


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def compute_ece(y_true, y_probs, n_bins=10):
    """
    Compute Expected Calibration Error (ECE):
      - Partition predictions into n_bins equal-width bins over [0, 1].
      - For each non-empty bin m:
          acc_m = mean(y_true in bin m)
          conf_m = mean(y_probs in bin m)
          ECE += (len(bin_m) / N) * |acc_m - conf_m|
    Return ECE as a float.
    """
    # TODO: Implement ECE
    raise NotImplementedError


def fit_platt_scaler(logits, y_true, lr=0.2, epochs=400):
    """
    Fit Platt scaling parameters (a, b) minimizing binary cross-entropy of
    p_i = sigmoid(a * logits[i] + b):
      dL/da = (1/N) * sum((p_i - y_i) * logits[i])
      dL/db = (1/N) * sum(p_i - y_i)
    Initialize a=1.0, b=0.0 and return (a, b).
    """
    # TODO: Implement Platt scaling gradient descent
    raise NotImplementedError


def compare_bandits(true_probs, n_rounds=10000, seed=42):
    """
    Simulate n_rounds of both UCB1 and Thompson Sampling (Beta-Bernoulli)
    on Bernoulli arms with probabilities `true_probs`:
      - UCB1: pull each arm once first, then argmax_a (mean_a + 1.414 * sqrt(ln(t) / N_a)).
      - Thompson Sampling: start alpha=[1..1], beta=[1..1], sample rng.betavariate(alpha[a], beta[a]).
      - Use a separate rng = random.Random(seed) for environment rewards.
      - Track cumulative regret: sum(max(true_probs) - true_probs[chosen_arm]).
    Return (ucb1_regret, ts_regret).
    """
    # TODO: Implement UCB1 and Thompson Sampling simulation
    raise NotImplementedError
