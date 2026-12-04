"""
From-Scratch Differentiable Architecture Search (DARTS) Cell Op-Selector (Pure Python).

Demonstrates:
1. Continuous relaxation over discrete candidate operations using softmax(alpha).
2. Mixed operation output: o_bar(x) = sum_k p_k * op_k(x).
3. Bi-level optimization:
   - Inner step: update operation weights `w` on training data.
   - Outer step: update architecture logits `alpha` on validation data.
4. Discretization: selecting argmax(alpha) to recover the winning operation.
"""

import math
import random


def softmax(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def make_synthetic_signal(n_samples=160, seed=12):
    """
    Target function is y = 1.5 * x^2 + 0.2 * x (strongly quadratic).
    DARTS should discover that the 'square' op beats 'zero', 'identity', and 'relu'.
    """
    rng = random.Random(seed)
    data = []
    for _ in range(n_samples):
        x = rng.uniform(-2.0, 2.0)
        y = 1.5 * (x ** 2) + 0.2 * x + rng.gauss(0.0, 0.05)
        data.append((x, y))
    return data


class CandidateOps:
    """
    Four candidate operations, each parameterized by a scalar weight w_k:
    0: zero(x)     = 0
    1: identity(x) = w_1 * x
    2: relu(x)     = w_2 * max(0, x)
    3: square(x)   = w_3 * (x^2)
    """

    NAMES = ["zero", "identity", "relu", "square"]

    def __init__(self):
        self.w = [0.0, 0.5, 0.5, 0.5]

    def forward_all(self, x):
        return [
            0.0,
            self.w[1] * x,
            self.w[2] * (x if x > 0.0 else 0.0),
            self.w[3] * (x * x),
        ]

    def d_op_d_w(self, x):
        return [
            0.0,
            x,
            (x if x > 0.0 else 0.0),
            x * x,
        ]


def run_darts_search(epochs=120, lr_w=0.05, lr_alpha=0.25):
    data = make_synthetic_signal(n_samples=160, seed=12)
    train_data = data[:80]
    val_data = data[80:]

    ops = CandidateOps()
    alphas = [0.0, 0.0, 0.0, 0.0]  # Equal uniform start (0.25 each)

    for epoch in range(1, epochs + 1):
        probs = softmax(alphas)

        # 1. Inner step: update operation weights `w` on train_data
        grad_w = [0.0] * 4
        for x, y in train_data:
            op_outs = ops.forward_all(x)
            pred = sum(p * o for p, o in zip(probs, op_outs))
            d_loss_d_pred = 2.0 * (pred - y) / len(train_data)
            d_outs_dw = ops.d_op_d_w(x)
            for k in range(4):
                grad_w[k] += d_loss_d_pred * probs[k] * d_outs_dw[k]

        for k in range(4):
            ops.w[k] -= lr_w * grad_w[k]

        # 2. Outer step: update architecture parameters `alpha` on val_data
        probs = softmax(alphas)
        grad_alpha = [0.0] * 4
        val_loss = 0.0
        for x, y in val_data:
            op_outs = ops.forward_all(x)
            pred = sum(p * o for p, o in zip(probs, op_outs))
            err = pred - y
            val_loss += (err * err) / len(val_data)
            d_loss_d_pred = 2.0 * err / len(val_data)

            # Softmax Jacobian: d(p_j)/d(alpha_k) = p_j * (delta_jk - p_k)
            # Therefore d(pred)/d(alpha_k) = p_k * (op_k(x) - pred)
            for k in range(4):
                grad_alpha[k] += d_loss_d_pred * probs[k] * (op_outs[k] - pred)

        for k in range(4):
            alphas[k] -= lr_alpha * grad_alpha[k]

        if epoch in (1, 20, 60, epochs):
            p_str = ", ".join(
                f"{name}={p:.3f}" for name, p in zip(CandidateOps.NAMES, softmax(alphas))
            )
            print(f"Epoch {epoch:3d} | Val MSE: {val_loss:.4f} | {p_str}")

    best_idx = max(range(4), key=lambda k: alphas[k])
    print(f"\nDiscretized Winning Op: {CandidateOps.NAMES[best_idx]} (w={ops.w[best_idx]:.3f})")
    return alphas, ops.w


if __name__ == "__main__":
    run_darts_search()
