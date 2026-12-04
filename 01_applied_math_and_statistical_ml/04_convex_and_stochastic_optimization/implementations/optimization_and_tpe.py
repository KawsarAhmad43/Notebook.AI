"""
01.04 — Optimization Dynamics, Lagrange Duals & Bayesian HPO / TPE (Pure Python)

Demonstrates:
1. Saddle point & ill-conditioned ravine: Vanilla GD vs Momentum vs Adam.
2. Lagrangian & KKT complementary slackness on a constrained quadratic problem.
3. From-scratch Tree-structured Parzen Estimator (TPE) + MedianPruner vs Random Search
   on a multi-hyperparameter ML training surrogate.
"""

import math
import random
import statistics


# ---------------------------------------------------------------------------
# 1. Part A: Optimization Landscapes (Ravine & Saddle Point)
# ---------------------------------------------------------------------------

def ravine_loss_and_grad(x: float, y: float) -> tuple[float, tuple[float, float]]:
    """f(x, y) = 0.05 * x^2 + 25.0 * y^2  (condition number kappa = 500)."""
    loss = 0.05 * x * x + 25.0 * y * y
    return loss, (0.1 * x, 50.0 * y)


def demo_ravine_optimizers() -> None:
    print("=" * 65)
    print("PART A: Ill-Conditioned Ravine (kappa = 500): GD vs Momentum vs Adam")
    print("=" * 65)
    start = (8.0, 0.5)
    steps = 80

    # 1. Vanilla GD (lr=0.038 is right below 2/50 = 0.04 stability limit!)
    x, y = start
    lr_gd = 0.038
    for _ in range(steps):
        _, (gx, gy) = ravine_loss_and_grad(x, y)
        x -= lr_gd * gx
        y -= lr_gd * gy
    loss_gd, _ = ravine_loss_and_grad(x, y)

    # 2. GD + Momentum (beta=0.9)
    x_m, y_m = start
    vx, vy = 0.0, 0.0
    lr_mom, beta = 0.015, 0.9
    for _ in range(steps):
        _, (gx, gy) = ravine_loss_and_grad(x_m, y_m)
        vx = beta * vx + gx
        vy = beta * vy + gy
        x_m -= lr_mom * vx
        y_m -= lr_mom * vy
    loss_mom, _ = ravine_loss_and_grad(x_m, y_m)

    # 3. Adam (per-coordinate adaptive scaling)
    x_a, y_a = start
    mx, my, vx_a, vy_a = 0.0, 0.0, 0.0, 0.0
    lr_adam, b1, b2, eps = 0.15, 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        _, (gx, gy) = ravine_loss_and_grad(x_a, y_a)
        mx = b1 * mx + (1.0 - b1) * gx
        my = b1 * my + (1.0 - b1) * gy
        vx_a = b2 * vx_a + (1.0 - b2) * gx * gx
        vy_a = b2 * vy_a + (1.0 - b2) * gy * gy
        mx_hat = mx / (1.0 - b1 ** t)
        my_hat = my / (1.0 - b1 ** t)
        vx_hat = vx_a / (1.0 - b2 ** t)
        vy_hat = vy_a / (1.0 - b2 ** t)
        x_a -= lr_adam * mx_hat / (math.sqrt(vx_hat) + eps)
        y_a -= lr_adam * my_hat / (math.sqrt(vy_hat) + eps)
    loss_adam, _ = ravine_loss_and_grad(x_a, y_a)

    print(f"After {steps} steps from {start}:")
    print(f"  Vanilla GD (lr=0.038):  loss = {loss_gd:.5f} at ({x:.3f}, {y:.3f})")
    print(f"  Momentum   (beta=0.9):  loss = {loss_mom:.5f} at ({x_m:.3f}, {y_m:.3f})")
    print(f"  Adam       (lr=0.15):   loss = {loss_adam:.5f} at ({x_a:.3f}, {y_a:.3f})\n")


# ---------------------------------------------------------------------------
# 2. Part B: Lagrangian & KKT Complementary Slackness
# ---------------------------------------------------------------------------

def demo_kkt_intuition() -> None:
    print("=" * 65)
    print("PART B: KKT Complementary Slackness (Constrained Optimization)")
    print("=" * 65)
    # Minimize f(x) = (x - 4)^2 subject to g(x) = x - 2 <= 0 (so x <= 2).
    # Unconstrained min is x=4 (infeasible). Active constraint pins x* = 2.
    # Stationarity: df/dx + lambda * dg/dx = 2(x - 4) + lambda * 1 = 0 => lambda* = 4.
    x_star = 2.0
    lambda_star = 4.0
    g_val = x_star - 2.0
    print(f"Active constraint: x*={x_star}, g(x*)={g_val:.1f}, lambda*={lambda_star:.1f}")
    print(f"Complementary slackness lambda*g(x*) = {lambda_star * g_val:.1f} (must be 0!)")

    # If constraint were x <= 6 (inactive at x=4), then g(4) = -2 < 0 => lambda* = 0.
    print("Inactive constraint (x <= 6): x*=4.0, g(4)=-2.0 < 0 => lambda*=0.0\n")


# ---------------------------------------------------------------------------
# 3. Part C: From-Scratch TPE (Tree-structured Parzen Estimator) + MedianPruner
# ---------------------------------------------------------------------------

def kde_density(x: float, samples: list[float], bandwidth: float) -> float:
    """1D Gaussian Kernel Density Estimate."""
    inv_bw = 1.0 / max(bandwidth, 1e-6)
    norm = inv_bw / math.sqrt(2.0 * math.pi)
    total = 0.0
    for s in samples:
        z = (x - s) * inv_bw
        total += math.exp(-0.5 * z * z)
    return total / len(samples) * norm


def tpe_suggest(
    trials: list[tuple[list[float], float]],
    bounds: list[tuple[float, float]],
    rng: random.Random,
    gamma: float = 0.25,
    n_startup: int = 8,
    n_candidates: int = 40,
) -> list[float]:
    """
    Propose next hyperparameter vector x maximizing l(x) / g(x):
      - l(x): KDE over top gamma fraction of completed trials
      - g(x): KDE over remaining (1 - gamma) trials
    """
    if len(trials) < n_startup:
        return [rng.uniform(lo, hi) for lo, hi in bounds]

    sorted_trials = sorted(trials, key=lambda t: t[1])
    n_good = max(2, int(math.ceil(gamma * len(sorted_trials))))
    good_params = [t[0] for t in sorted_trials[:n_good]]
    bad_params = [t[0] for t in sorted_trials[n_good:]]
    if not bad_params:
        return [rng.uniform(lo, hi) for lo, hi in bounds]

    dim = len(bounds)
    # Propose per-dimension candidates and score via product of 1D KDE ratios
    best_x: list[float] = []
    best_ei_score = -1.0

    for _ in range(n_candidates):
        cand = []
        ei_ratio = 1.0
        for d_idx, (lo, hi) in enumerate(bounds):
            good_d = [p[d_idx] for p in good_params]
            bad_d = [p[d_idx] for p in bad_params]
            bw_good = max(0.05 * (hi - lo), statistics.pstdev(good_d) * 1.06)
            bw_bad = max(0.05 * (hi - lo), statistics.pstdev(bad_d) * 1.06)

            # Sample candidate from one of the good KDE components 70% of the time
            if rng.random() < 0.7:
                center = rng.choice(good_d)
                val = min(hi, max(lo, rng.gauss(center, bw_good)))
            else:
                val = rng.uniform(lo, hi)
            cand.append(val)

            l_val = kde_density(val, good_d, bw_good) + 1e-12
            g_val = kde_density(val, bad_d, bw_bad) + 1e-12
            ei_ratio *= l_val / g_val

        if ei_ratio > best_ei_score:
            best_ei_score = ei_ratio
            best_x = cand

    return best_x


def should_prune_median(
    step: int, current_loss: float, history_by_step: dict[int, list[float]]
) -> bool:
    """Prune trial if its intermediate loss is worse than the median of prior trials."""
    past = history_by_step.get(step, [])
    if len(past) < 5:
        return False
    return current_loss > statistics.median(past)


def simulate_training_curve(params: list[float], n_epochs: int = 10) -> list[float]:
    """
    Surrogate 4-hyperparameter ML training objective:
      params = [log10_lr, log10_wd, dropout, label_smooth]
      Optimum near: [-3.0, -4.0, 0.2, 0.1] -> final val loss ~ 0.15
    """
    lr, wd, drop, ls = params
    base_loss = (
        0.8 * ((lr + 3.0) ** 2)
        + 0.3 * ((wd + 4.0) ** 2)
        + 1.5 * ((drop - 0.2) ** 2)
        + 1.0 * ((ls - 0.1) ** 2)
        + 0.15
    )
    # Exponentially decaying curve toward base_loss
    return [base_loss + 1.5 * math.exp(-0.45 * (ep + 1)) for ep in range(n_epochs)]


def demo_tpe_vs_random() -> None:
    print("=" * 65)
    print("PART C: Random Search vs TPE + MedianPruner (4 Hyperparameters)")
    print("=" * 65)
    bounds = [(-5.0, -1.0), (-6.0, -1.0), (0.0, 0.6), (0.0, 0.3)]
    n_trials = 35
    n_epochs = 10

    # 1. Random Search (full epochs every trial)
    rng_rand = random.Random(42)
    best_rand = float("inf")
    rand_epochs_used = 0
    for _ in range(n_trials):
        p = [rng_rand.uniform(lo, hi) for lo, hi in bounds]
        curve = simulate_training_curve(p, n_epochs=n_epochs)
        rand_epochs_used += n_epochs
        best_rand = min(best_rand, curve[-1])

    # 2. TPE + MedianPruner
    rng_tpe = random.Random(42)
    completed_trials: list[tuple[list[float], float]] = []
    history_by_step: dict[int, list[float]] = {ep: [] for ep in range(n_epochs)}
    best_tpe = float("inf")
    tpe_epochs_used = 0
    pruned_count = 0

    for _ in range(n_trials):
        p = tpe_suggest(completed_trials, bounds, rng_tpe)
        curve = simulate_training_curve(p, n_epochs=n_epochs)
        pruned = False
        for ep, loss_val in enumerate(curve):
            tpe_epochs_used += 1
            history_by_step[ep].append(loss_val)
            if ep in (2, 5) and should_prune_median(ep, loss_val, history_by_step):
                pruned = True
                pruned_count += 1
                break
        if not pruned:
            final_loss = curve[-1]
            completed_trials.append((p, final_loss))
            best_tpe = min(best_tpe, final_loss)

    print(f"Random Search:     best val_loss = {best_rand:.4f}, epochs used = {rand_epochs_used}")
    print(
        f"TPE + MedianPrune: best val_loss = {best_tpe:.4f}, epochs used = {tpe_epochs_used} "
        f"({pruned_count}/{n_trials} trials pruned early!)"
    )


if __name__ == "__main__":
    demo_ravine_optimizers()
    demo_kkt_intuition()
    demo_tpe_vs_random()
