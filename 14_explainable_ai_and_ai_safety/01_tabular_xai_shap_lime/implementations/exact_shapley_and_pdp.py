"""From-scratch Tabular XAI in pure Python (zero external dependencies).

Implements:
1. Exact Shapley values via O(2^M) coalition enumeration.
2. Permutation importance trap under collinear features.
3. PDP vs. ICE curves exposing opposite subgroup trends.
4. LIME local weighted ridge-regression surrogate.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Callable, List, Sequence, Tuple


def exact_shapley_values(
    value_fn: Callable[[Tuple[int, ...]], float],
    num_features: int,
) -> List[float]:
    """Compute exact Shapley values for all M features.

    Args:
        value_fn: Maps a sorted tuple of present feature indices S to v(S).
        num_features: Total number of features M.

    Returns:
        List of M Shapley attributions phi_0, ..., phi_{M-1}.
    """
    m_fact = math.factorial(num_features)
    all_features = list(range(num_features))
    phis = [0.0] * num_features

    for i in range(num_features):
        others = [j for j in all_features if j != i]
        phi_i = 0.0
        for s_size in range(num_features):
            weight = (
                math.factorial(s_size) * math.factorial(num_features - s_size - 1)
            ) / m_fact
            for subset in itertools.combinations(others, s_size):
                s_with_i = tuple(sorted(subset + (i,)))
                marginal = value_fn(s_with_i) - value_fn(subset)
                phi_i += weight * marginal
        phis[i] = phi_i

    return phis


def make_interventional_value_fn(
    model_fn: Callable[[Sequence[float]], float],
    x: Sequence[float],
    background: Sequence[Sequence[float]],
) -> Callable[[Tuple[int, ...]], float]:
    """Build v(S) = E_{bg}[f(x_S, X_{bg, ~S})] using a background dataset."""

    def value_fn(present: Tuple[int, ...]) -> float:
        present_set = set(present)
        total = 0.0
        for bg_row in background:
            hybrid = [
                x[j] if j in present_set else bg_row[j] for j in range(len(x))
            ]
            total += model_fn(hybrid)
        return total / len(background)

    return value_fn


def permutation_importance_mse(
    model_fn: Callable[[Sequence[float]], float],
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    seed: int = 42,
) -> List[float]:
    """Compute validation MSE increase when each column is shuffled."""
    rng = random.Random(seed)
    n = len(X)
    m = len(X[0])

    def mse(rows: Sequence[Sequence[float]]) -> float:
        return sum((model_fn(r) - target) ** 2 for r, target in zip(rows, y)) / n

    base_mse = mse(X)
    importances: List[float] = []
    for col in range(m):
        shuffled_col = [row[col] for row in X]
        rng.shuffle(shuffled_col)
        perm_X = [
            [shuffled_col[i] if j == col else X[i][j] for j in range(m)]
            for i in range(n)
        ]
        importances.append(mse(perm_X) - base_mse)
    return importances


def compute_pdp_and_ice(
    model_fn: Callable[[Sequence[float]], float],
    X: Sequence[Sequence[float]],
    feature_idx: int,
    grid: Sequence[float],
) -> Tuple[List[float], List[List[float]]]:
    """Return (pdp_values, ice_curves) over `grid` for `feature_idx`."""
    ice_curves: List[List[float]] = []
    for row in X:
        curve = []
        for val in grid:
            modified = list(row)
            modified[feature_idx] = val
            curve.append(model_fn(modified))
        ice_curves.append(curve)

    pdp = [
        sum(ice_curves[r][g] for r in range(len(X))) / len(X)
        for g in range(len(grid))
    ]
    return pdp, ice_curves


def _solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    aug = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            continue
        for r in range(col + 1, n):
            factor = aug[r][col] / diag
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]

    w = [0.0] * n
    for r in range(n - 1, -1, -1):
        if abs(aug[r][r]) < 1e-12:
            continue
        rhs = aug[r][n] - sum(aug[r][c] * w[c] for c in range(r + 1, n))
        w[r] = rhs / aug[r][r]
    return w


def lime_local_surrogate(
    model_fn: Callable[[Sequence[float]], float],
    x: Sequence[float],
    num_samples: int = 300,
    kernel_width: float = 0.75,
    l2_reg: float = 1e-3,
    seed: int = 7,
) -> Tuple[float, List[float]]:
    """Fit a local weighted ridge linear model around x.

    Returns:
        (intercept, feature_weights)
    """
    rng = random.Random(seed)
    m = len(x)
    # Design matrix has bias 1.0 + m features
    dim = m + 1
    XtWX = [[0.0] * dim for _ in range(dim)]
    XtWy = [0.0] * dim

    for _ in range(num_samples):
        z = [x[j] + rng.gauss(0.0, 0.5) for j in range(m)]
        dist_sq = sum((z[j] - x[j]) ** 2 for j in range(m))
        w = math.exp(-dist_sq / (kernel_width ** 2))
        y_pred = model_fn(z)
        feat = [1.0] + z
        for r in range(dim):
            XtWy[r] += w * feat[r] * y_pred
            for c in range(dim):
                XtWX[r][c] += w * feat[r] * feat[c]

    for j in range(1, dim):
        XtWX[j][j] += l2_reg

    coeffs = _solve_linear_system(XtWX, XtWy)
    return coeffs[0], coeffs[1:]


def main() -> None:
    rng = random.Random(0)
    # 4 features: x0 and x1 are strongly collinear (x1 = x0 + tiny noise);
    # x2 is independent; x3 is a dummy noise feature.
    X: List[List[float]] = []
    y: List[float] = []
    for _ in range(80):
        x0 = rng.uniform(-1.0, 1.0)
        x1 = x0 + rng.gauss(0.0, 0.01)
        x2 = rng.uniform(-1.0, 1.0)
        x3 = rng.uniform(-1.0, 1.0)
        X.append([x0, x1, x2, x3])
        y.append(2.0 * x0 + 0.5 * x2)

    # Model uses x0 and x1 symmetrically as max/avg: 1.0*x0 + 1.0*x1 + 0.5*x2
    # Wait: to show permutation trap, imagine a model that only uses x1 if x0 is
    # missing, or a redundant gate: 2.0 * (0.5*x0 + 0.5*x1) + 0.5*x2.
    def collinear_model(row: Sequence[float]) -> float:
        return row[0] + row[1] + 0.5 * row[2]

    perm_imp = permutation_importance_mse(collinear_model, X, y)
    print("1. Permutation Importance MSE drop (x0, x1, x2, x3):")
    print("  ", [round(v, 4) for v in perm_imp])

    x_target = [0.8, 0.8, -0.4, 0.5]
    v_fn = make_interventional_value_fn(collinear_model, x_target, X[:20])
    phis = exact_shapley_values(v_fn, num_features=4)
    print("\n2. Exact Shapley values for x =", x_target)
    print("   phis      =", [round(p, 4) for p in phis])
    print("   sum(phis) =", round(sum(phis), 4),
          "| f(x) - E[f] =", round(v_fn((0, 1, 2, 3)) - v_fn(()), 4))

    # 3. PDP vs ICE cancellation demo
    # f(x0, x1) = x0 * x1 where x1 is +1 for half the rows and -1 for half
    het_X = [[0.0, 1.0], [0.0, -1.0], [0.5, 1.0], [0.5, -1.0]]
    pdp, ice = compute_pdp_and_ice(lambda r: r[0] * r[1], het_X, 0, [-1.0, 0.0, 1.0])
    print("\n3. PDP vs ICE on heterogeneous model f(x0, x1) = x0 * x1:")
    print("   PDP (averages to 0!):", [round(v, 3) for v in pdp])
    print("   ICE row 0 (x1=+1)   :", [round(v, 3) for v in ice[0]])
    print("   ICE row 1 (x1=-1)   :", [round(v, 3) for v in ice[1]])

    # 4. LIME local surrogate
    intercept, weights = lime_local_surrogate(collinear_model, x_target)
    print("\n4. LIME local weights (expected ~[1.0, 1.0, 0.5, 0.0]):")
    print("   intercept =", round(intercept, 4), "weights =", [round(w, 4) for w in weights])


if __name__ == "__main__":
    main()
