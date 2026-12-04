"""
Verification suite for Exercise 01.1.1 (ex_01_mle_map.py).
Run from the topic folder or repo root:
    python 01_applied_math_and_statistical_ml/01_probability_mle_map_bayes/exercises/verify_ex_01.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_mle_map as ex  # noqa: E402


def test_gaussian_mle_nll() -> None:
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 3.0]
    sigma = 2.0
    expected_zero_err = 0.5 * math.log(2.0 * math.pi * (sigma ** 2))
    got = ex.gaussian_mle_nll(y_true, y_pred, sigma=sigma)
    assert abs(got - expected_zero_err) < 1e-6, f"Expected {expected_zero_err}, got {got}"

    y_pred2 = [2.0, 2.0, 2.0]  # squared errors: 1, 0, 1 => mean sq err = 2/3
    expected2 = expected_zero_err + (2.0 / 3.0) / (2.0 * (sigma ** 2))
    got2 = ex.gaussian_mle_nll(y_true, y_pred2, sigma=sigma)
    assert abs(got2 - expected2) < 1e-6, f"Expected {expected2}, got {got2}"


def test_beta_posterior_update() -> None:
    a, b, mean = ex.beta_posterior_update(2.0, 2.0, successes=3, trials=3)
    assert abs(a - 5.0) < 1e-9 and abs(b - 2.0) < 1e-9
    assert abs(mean - (5.0 / 7.0)) < 1e-9


def test_ridge_and_lasso_shrinkage() -> None:
    rng = random.Random(123)
    true_w = [4.0, 0.0, 0.0, 0.0]
    X, y = [], []
    for _ in range(30):
        x0 = rng.gauss(0.0, 1.0)
        x1 = x0 + rng.gauss(0.0, 0.05)  # collinear with x0
        x2 = rng.gauss(0.0, 1.0)
        x3 = rng.gauss(0.0, 1.0)
        row = [x0, x1, x2, x3]
        X.append(row)
        y.append(sum(a * b for a, b in zip(row, true_w)) + rng.gauss(0.0, 0.3))

    w_mle = ex.fit_ridge_map(X, y, l2_lambda=0.0)
    w_ridge = ex.fit_ridge_map(X, y, l2_lambda=5.0)
    w_lasso = ex.fit_lasso_map(X, y, l1_lambda=8.0, n_iters=400)

    norm_mle = sum(v ** 2 for v in w_mle)
    norm_ridge = sum(v ** 2 for v in w_ridge)
    assert norm_ridge < norm_mle, (
        f"Ridge L2 norm ({norm_ridge:.3f}) should be smaller than MLE ({norm_mle:.3f})"
    )

    zero_count = sum(1 for v in w_lasso if abs(v) < 1e-6)
    assert zero_count >= 2, f"Expected Lasso to zero out >=2 irrelevant weights, got {w_lasso}"


if __name__ == "__main__":
    tests = [
        ("Gaussian MLE NLL", test_gaussian_mle_nll),
        ("Beta Posterior Update", test_beta_posterior_update),
        ("Ridge & Lasso Shrinkage", test_ridge_and_lasso_shrinkage),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print("\nAll 01.01 verification checks passed!")
