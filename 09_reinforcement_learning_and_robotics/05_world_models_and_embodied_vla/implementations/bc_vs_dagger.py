"""
09.05 — Imitation Learning: Behavior Cloning (Covariate Shift) vs. DAgger

Pure-Python 1D lane-keeping demo:
  - State `x`: lateral offset from road center (target x = 0.0).
  - Transition: `x_{t+1} = 1.15 * x_t + action + noise` (unstable drift if uncorrected!).
  - Expert policy: `a* = -0.6 * x` (pulls car smoothly back toward 0).
  - Crucial twist: Expert demonstrations start near `x = 0` (|x| <= 0.2), so a
    Behavior Cloning (BC) model trained only on expert states sees almost no
    off-center states, learns an under-corrected slope, and drifts off-road!
  - DAgger rolls out the learner, queries the expert on the learner's visited
    states, aggregates the dataset, and eliminates covariate shift.
"""

import random
from typing import List, Tuple


def expert_policy(x: float) -> float:
    return -0.6 * x


def step_env(x: float, action: float, rng: random.Random, noise_std: float = 0.05) -> float:
    return 1.15 * x + action + rng.gauss(0.0, noise_std)


def fit_linear_policy(data: List[Tuple[float, float]]) -> float:
    """Least-squares fit for `action = w * x` (no intercept)."""
    num = sum(x * a for x, a in data)
    den = sum(x * x for x, _ in data) + 1e-8
    return num / den


def evaluate_policy(w: float, episodes: int = 20, horizon: int = 30, seed: int = 0) -> float:
    rng = random.Random(seed)
    total_abs_err = 0.0
    for _ in range(episodes):
        x = rng.uniform(-0.2, 0.2)
        for _ in range(horizon):
            a = w * x
            x = step_env(x, a, rng, noise_std=0.08)
            total_abs_err += abs(x)
    return total_abs_err / (episodes * horizon)


def main() -> None:
    rng = random.Random(42)
    # 1. Expert-only dataset: expert keeps |x| small, and suppose BC has a slight
    #    capacity/regularization bias or noisy labels near 0 -> under-steers!
    expert_data: List[Tuple[float, float]] = []
    for _ in range(10):
        x = rng.uniform(-0.1, 0.1)
        for _ in range(20):
            # Slight human demonstration noise near center causes BC to underfit slope
            a_noisy = expert_policy(x) + rng.gauss(0.0, 0.06)
            expert_data.append((x, a_noisy))
            x = step_env(x, expert_policy(x), rng, noise_std=0.02)

    w_bc = fit_linear_policy(expert_data)
    bc_err = evaluate_policy(w_bc)
    print(f"Behavior Cloning: learned slope w={w_bc:+.3f} (expert=-0.600) | Mean |x| drift={bc_err:.3f}")

    # 2. DAgger: roll out learner, query expert on learner's drifted states, aggregate!
    dagger_data = list(expert_data)
    w_dagger = w_bc
    for it in range(1, 5):
        for _ in range(5):
            x = rng.uniform(-0.2, 0.2)
            for _ in range(20):
                dagger_data.append((x, expert_policy(x)))
                x = step_env(x, w_dagger * x, rng, noise_std=0.08)
        w_dagger = fit_linear_policy(dagger_data)
        err = evaluate_policy(w_dagger)
        print(f"DAgger iter {it}:    learned slope w={w_dagger:+.3f} | Mean |x| drift={err:.3f}")


if __name__ == "__main__":
    main()
