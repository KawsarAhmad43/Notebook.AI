"""From-scratch EWC Continual Learning, FedAvg Federated Learning, and Per-Sample DP-SGD.

Pure Python stdlib (zero external dependencies).
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def mse_grad(w: list[float], x: Sequence[float], y: float) -> tuple[float, list[float]]:
    pred = sum(wi * xi for wi, xi in zip(w, x))
    err = pred - y
    return 0.5 * err * err, [err * xi for xi in x]


def demo_ewc():
    # Task A depends mainly on feature 0 (y = 2.0 * x0)
    # Task B depends mainly on feature 1 (y = -3.0 * x1)
    rng = random.Random(42)
    task_a = [([rng.gauss(0, 1), rng.gauss(0, 0.05)], 0.0) for _ in range(40)]
    task_a = [(x, 2.0 * x[0]) for x, _ in task_a]
    task_b = [([rng.gauss(0, 0.05), rng.gauss(0, 1)], 0.0) for _ in range(40)]
    task_b = [(x, -3.0 * x[1]) for x, _ in task_b]

    # Train on Task A
    w_a = [0.0, 0.0]
    for _ in range(80):
        for x, y in task_a:
            _, g = mse_grad(w_a, x, y)
            w_a = [wi - 0.05 * gi for wi, gi in zip(w_a, g)]

    # Approximate Fisher diagonal F_i = E[g_i^2] on Task A (with unit-variance probe)
    fisher = [0.0, 0.0]
    for x, y in task_a:
        _, g = mse_grad(w_a, x, y)
        # Sensitivity wrt each weight is x_i^2 for linear regression
        fisher[0] += x[0] ** 2 / len(task_a)
        fisher[1] += x[1] ** 2 / len(task_a)

    # Naive fine-tune on Task B (with conflicting noisy x0 target)
    task_b_conflict = [([1.0, x[1]], -3.0 * x[1]) for x, _ in task_b]
    w_naive = list(w_a)
    w_ewc = list(w_a)
    lam = 8.0
    for _ in range(80):
        for x, y in task_b_conflict:
            _, gn = mse_grad(w_naive, x, y)
            w_naive = [wi - 0.02 * gi for wi, gi in zip(w_naive, gn)]
            _, ge = mse_grad(w_ewc, x, y)
            for i in range(2):
                ewc_penalty = lam * fisher[i] * (w_ewc[i] - w_a[i])
                w_ewc[i] -= 0.02 * (ge[i] + ewc_penalty)

    loss_a_naive = sum(mse_grad(w_naive, x, y)[0] for x, y in task_a) / len(task_a)
    loss_a_ewc = sum(mse_grad(w_ewc, x, y)[0] for x, y in task_a) / len(task_a)
    print(f"EWC Demo -> Task A MSE after Task B: Naive={loss_a_naive:.4f} (forgot!) vs EWC={loss_a_ewc:.4f}")


def fedavg_step(client_weights: list[list[float]], client_sizes: list[int]) -> list[float]:
    total_n = sum(client_sizes)
    dim = len(client_weights[0])
    return [
        sum((n / total_n) * w[d] for w, n in zip(client_weights, client_sizes))
        for d in range(dim)
    ]


def demo_fedavg():
    # 3 clients with different dataset sizes [10, 30, 60]
    rng = random.Random(7)
    clients = [
        [( [x := rng.uniform(-2, 2)], 2.5 * x + 0.1) for _ in range(10)],
        [( [x := rng.uniform(-2, 2)], 2.5 * x - 0.1) for _ in range(30)],
        [( [x := rng.uniform(-2, 2)], 2.5 * x + 0.0) for _ in range(60)],
    ]
    w_global = [0.0]
    for rnd in range(10):
        local_ws = []
        for cdata in clients:
            w_loc = list(w_global)
            for _ in range(3):
                for x, y in cdata:
                    _, g = mse_grad(w_loc, x, y)
                    w_loc[0] -= 0.02 * g[0]
            local_ws.append(w_loc)
        w_global = fedavg_step(local_ws, [len(c) for c in clients])
    print(f"FedAvg Demo -> learned w={w_global[0]:.4f} (true=2.5000)")


def clip_per_sample_grad(g: list[float], max_norm: float) -> list[float]:
    norm = math.sqrt(sum(v * v for v in g))
    scale = min(1.0, max_norm / (norm + 1e-12))
    return [v * scale for v in g]


def demo_dp_sgd():
    rng = random.Random(11)
    data = [([x := rng.gauss(0, 1)], 1.8 * x) for _ in range(64)]
    w = [0.0]
    C = 1.0
    sigma = 0.5
    lr = 0.1
    for _ in range(40):
        clipped_sum = [0.0]
        for x, y in data:
            _, g = mse_grad(w, x, y)
            cg = clip_per_sample_grad(g, C)
            clipped_sum[0] += cg[0]
        noisy_grad = (clipped_sum[0] + rng.gauss(0.0, sigma * C)) / len(data)
        w[0] -= lr * noisy_grad
    print(f"DP-SGD Demo (C={C}, sigma={sigma}) -> private w={w[0]:.4f} (true=1.8000)")


if __name__ == "__main__":
    demo_ewc()
    demo_fedavg()
    demo_dp_sgd()
