"""
Exercise 17.03.1: Build Split Conformal Prediction & Ensemble Uncertainty from scratch.

Complete all 4 TODOs below, then run:
    python verify_ex_01.py
"""

import math
from typing import List, Tuple


def conformal_quantile(scores: List[float], alpha: float) -> float:
    """
    Compute the finite-sample conformal quantile for calibration scores.

    Hint:
      1. Let n = len(scores). Raise ValueError if n == 0 or alpha not in (0, 1).
      2. Sort scores ascending.
      3. Compute 1-indexed rank k = math.ceil((n + 1) * (1.0 - alpha)).
      4. If k > n, return float("inf"). Otherwise return sorted_scores[k - 1].
    """
    # TODO: Implement finite-sample conformal quantile
    raise NotImplementedError("Implement conformal_quantile")


class SplitConformalRegressor:
    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_hat: float = 0.0

    def calibrate(self, y_true: List[float], y_pred: List[float]) -> float:
        """
        Compute nonconformity scores |y_true - y_pred| and set self.q_hat.
        Return self.q_hat.
        """
        # TODO: Implement calibration
        raise NotImplementedError("Implement SplitConformalRegressor.calibrate")

    def predict_intervals(self, y_pred: List[float]) -> List[Tuple[float, float]]:
        """
        Return [(y_hat - self.q_hat, y_hat + self.q_hat), ...] for each y_hat in y_pred.
        """
        # TODO: Implement interval prediction
        raise NotImplementedError("Implement SplitConformalRegressor.predict_intervals")


class SplitConformalClassifier:
    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_hat: float = 1.0

    def calibrate_aps(self, probs_list: List[List[float]], y_true: List[int]) -> float:
        """
        Compute Adaptive Prediction Sets (APS) nonconformity scores:
          For each sample, sort class indices by descending probability and
          sum probabilities until (and including) the true class y_true[i].
          Then set self.q_hat = conformal_quantile(scores, self.alpha).
        """
        # TODO: Implement APS calibration
        raise NotImplementedError("Implement SplitConformalClassifier.calibrate_aps")

    def predict_sets_aps(self, probs_list: List[List[float]]) -> List[List[int]]:
        """
        For each probability vector, sort classes descending and add classes
        to the prediction set until cumulative probability >= self.q_hat.
        """
        # TODO: Implement APS prediction sets
        raise NotImplementedError("Implement SplitConformalClassifier.predict_sets_aps")


def ensemble_uncertainty(member_predictions: List[float]) -> Tuple[float, float]:
    """
    Given predictions from M ensemble members for a single input,
    return (mean_prediction, epistemic_std).
    """
    # TODO: Implement mean and population std across ensemble members
    raise NotImplementedError("Implement ensemble_uncertainty")
