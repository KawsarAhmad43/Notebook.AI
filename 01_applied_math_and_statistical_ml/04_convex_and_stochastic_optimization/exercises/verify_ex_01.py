"""
Verification suite for Exercise 01.4.1 (ex_01_opt_tpe.py).
Run:
    python 01_applied_math_and_statistical_ml/04_convex_and_stochastic_optimization/exercises/verify_ex_01.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_opt_tpe as ex  # noqa: E402


def test_momentum_step() -> None:
    p, v = ex.gd_with_momentum_step([1.0, -2.0], [0.5, -1.0], [0.2, 0.4], lr=0.1, beta=0.9)
    # v_new = [0.9*0.2 + 0.5, 0.9*0.4 - 1.0] = [0.68, -0.64]
    # p_new = [1.0 - 0.068, -2.0 + 0.064] = [0.932, -1.936]
    assert abs(v[0] - 0.68) < 1e-9 and abs(v[1] - (-0.64)) < 1e-9
    assert abs(p[0] - 0.932) < 1e-9 and abs(p[1] - (-1.936)) < 1e-9


def test_kkt_check() -> None:
    assert ex.check_kkt_complementary_slackness([0.0, -1.5], [3.0, 0.0]) is True
    assert ex.check_kkt_complementary_slackness([-1.5], [2.0]) is False
    assert ex.check_kkt_complementary_slackness([0.5], [0.0]) is False
    assert ex.check_kkt_complementary_slackness([0.0], [-1.0]) is False


def test_median_pruner() -> None:
    hist = {2: [0.5, 0.6, 0.7, 0.8]}  # median = 0.65
    assert ex.should_prune_median(2, 0.9, hist) is True
    assert ex.should_prune_median(2, 0.4, hist) is False
    assert ex.should_prune_median(1, 9.9, hist) is False


def test_tpe_converges_to_optimum() -> None:
    # Objective: f(x) = (x - 2.0)^2 on [-5, 5]
    rng = random.Random(77)
    trials: list[tuple[float, float]] = []
    for _ in range(30):
        x = ex.tpe_suggest_1d(trials, low=-5.0, high=5.0, rng=rng)
        loss = (x - 2.0) ** 2
        trials.append((x, loss))

    best_loss = min(t[1] for t in trials)
    assert best_loss < 0.05, f"Expected TPE to find near-optimal loss < 0.05, got {best_loss:.4f}"


if __name__ == "__main__":
    tests = [
        ("Momentum Step", test_momentum_step),
        ("KKT Complementary Slackness", test_kkt_check),
        ("MedianPruner", test_median_pruner),
        ("1D TPE Convergence", test_tpe_converges_to_optimum),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print("\nAll 01.04 verification checks passed!")
