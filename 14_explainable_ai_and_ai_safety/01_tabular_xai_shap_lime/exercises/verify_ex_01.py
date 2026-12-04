"""Verification tests for Ex 14.1.1 (pure Python)."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_shapley_trap as ex  # noqa: E402


def test_exact_shapley_axioms() -> None:
    # Non-linear 4-feature game: v(S) = 10 if {0,1} subset S, + 2*x2 + 0*x3
    # Specifically: v(S) = (3.0 if (0 in S and 1 in S) else 0.0) + (2.0 if 2 in S else 0.0)
    def v_fn(s):
        return (3.0 if (0 in s and 1 in s) else 0.0) + (2.0 if 2 in s else 0.0)

    phis = ex.exact_shapley_values(v_fn, 4)
    assert len(phis) == 4, f"Expected 4 values, got {len(phis)}"

    # Axiom 1: Efficiency -> sum(phis) == v(F) - v(())
    assert math.isclose(sum(phis), v_fn((0, 1, 2, 3)) - v_fn(()), rel_tol=1e-6), (
        f"Efficiency failed: sum={sum(phis)}"
    )
    # Axiom 2: Symmetry -> features 0 and 1 must get equal credit (1.5 each)
    assert math.isclose(phis[0], 1.5, abs_tol=1e-6) and math.isclose(
        phis[1], 1.5, abs_tol=1e-6
    ), f"Symmetry failed: {phis}"
    # Feature 2 contributes 2.0 independently
    assert math.isclose(phis[2], 2.0, abs_tol=1e-6), f"Expected phi_2=2.0, got {phis[2]}"
    # Axiom 3: Dummy -> feature 3 must get 0.0
    assert math.isclose(phis[3], 0.0, abs_tol=1e-6), f"Dummy failed: phi_3={phis[3]}"


def test_permutation_trap_and_pdp_ice() -> None:
    rng = random.Random(7)
    X = []
    y = []
    for _ in range(100):
        x0 = rng.choice([0.0, 1.0])
        x1 = x0  # exact collinear duplicate
        x2 = rng.uniform(-1.0, 1.0)
        X.append([x0, x1, x2])
        y.append(2.0 * x0 + 0.5 * x2)

    # Redundant OR-like gate: if x0 == 1 or x1 == 1 -> 2.0 + 0.5*x2
    # Wait: if model is 2.0 * max(x0, x1) + 0.5*x2:
    # Shuffling x0 only hurts rows where x0=0, x1=1 (becomes x0=1, x1=1 -> no change!)
    # Wait: when x0=0, x1=0 and x0 becomes 1 -> max becomes 1 (error!).
    # When x0=1, x1=1 and x0 becomes 0 -> max is STILL 1 (x1 rescues it!).
    def redundant_model(r):
        return 2.0 * max(r[0], r[1]) + 0.5 * r[2]

    imp = ex.permutation_importance_drop(redundant_model, X, y)
    assert len(imp) == 3
    assert imp[0] > 0.1 and imp[1] > 0.1

    # PDP vs ICE cancellation: f(x0, x1) = x0 * x1 with balanced +/-1 in x1
    het_X = [[0.0, 1.0], [0.0, -1.0], [0.2, 1.0], [0.2, -1.0]]
    pdp_change, ice_change = ex.detect_pdp_ice_cancellation(
        lambda r: r[0] * r[1], het_X, feature_idx=0, grid=[-1.0, 0.0, 1.0]
    )
    assert pdp_change < 1e-6, f"Expected flat PDP, got change {pdp_change}"
    assert math.isclose(ice_change, 2.0, abs_tol=1e-6), (
        f"Expected mean ICE change 2.0, got {ice_change}"
    )


if __name__ == "__main__":
    test_exact_shapley_axioms()
    test_permutation_trap_and_pdp_ice()
    print("ALL 14.01 VERIFICATION TESTS PASSED!")
