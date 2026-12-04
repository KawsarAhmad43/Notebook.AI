"""From-scratch Mechanistic Interpretability in pure Python (zero dependencies).

Implements:
1. Toy Superposition generator (N=5 sparse features in d_model=2).
2. Overcomplete Sparse Autoencoder (SAE) trained with SGD + L1 + unit-norm decoder.
3. Logit Lens across a 3-layer residual network.
4. Activation Patching (Causal Tracing) to locate the causal layer.
"""

from __future__ import annotations

import math
import random
from typing import Callable, List, Sequence, Tuple


def softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def make_superposition_data(
    num_samples: int = 400,
    n_features: int = 5,
    active_prob: float = 0.2,
    seed: int = 42,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Generate 2D vectors from 5 evenly-spaced sparse features."""
    rng = random.Random(seed)
    dirs = [
        (math.cos(2.0 * math.pi * k / n_features), math.sin(2.0 * math.pi * k / n_features))
        for k in range(n_features)
    ]
    xs: List[List[float]] = []
    zs: List[List[float]] = []
    for _ in range(num_samples):
        z = [
            rng.uniform(0.5, 1.5) if rng.random() < active_prob else 0.0
            for _ in range(n_features)
        ]
        if sum(z) == 0.0:
            z[rng.randrange(n_features)] = rng.uniform(0.5, 1.5)
        x = [
            sum(z[k] * dirs[k][0] for k in range(n_features)),
            sum(z[k] * dirs[k][1] for k in range(n_features)),
        ]
        xs.append(x)
        zs.append(z)
    return xs, zs


class SparseAutoencoderPure:
    """Overcomplete SAE: f = ReLU(W_enc(x - b_dec) + b_enc), x_hat = W_dec f + b_dec."""

    def __init__(self, d_model: int, d_dict: int, l1_coef: float = 0.05, seed: int = 0) -> None:
        rng = random.Random(seed)
        self.d_model = d_model
        self.d_dict = d_dict
        self.l1_coef = l1_coef

        self.w_enc = [
            [rng.gauss(0.0, 0.2) for _ in range(d_model)] for _ in range(d_dict)
        ]
        self.b_enc = [0.0] * d_dict
        self.w_dec = [
            [rng.gauss(0.0, 0.2) for _ in range(d_dict)] for _ in range(d_model)
        ]
        self.b_dec = [0.0] * d_model
        self.normalize_decoder()

    def normalize_decoder(self) -> None:
        """Enforce unit L2 norm on every column of W_dec."""
        for j in range(self.d_dict):
            norm = math.sqrt(sum(self.w_dec[i][j] ** 2 for i in range(self.d_model)))
            if norm > 1e-12:
                for i in range(self.d_model):
                    self.w_dec[i][j] /= norm

    def forward(self, x: Sequence[float]) -> Tuple[List[float], List[float], float]:
        x_centered = [x[i] - self.b_dec[i] for i in range(self.d_model)]
        f = []
        for j in range(self.d_dict):
            pre = self.b_enc[j] + sum(
                self.w_enc[j][i] * x_centered[i] for i in range(self.d_model)
            )
            f.append(max(0.0, pre))

        x_hat = [
            self.b_dec[i] + sum(self.w_dec[i][j] * f[j] for j in range(self.d_dict))
            for i in range(self.d_model)
        ]
        recon_loss = sum((x_hat[i] - x[i]) ** 2 for i in range(self.d_model))
        l1_loss = self.l1_coef * sum(abs(v) for v in f)
        return x_hat, f, recon_loss + l1_loss

    def train_step(self, x: Sequence[float], lr: float = 0.02) -> float:
        x_centered = [x[i] - self.b_dec[i] for i in range(self.d_model)]
        x_hat, f, loss = self.forward(x)

        # dL/dx_hat = 2 * (x_hat - x)
        dx_hat = [2.0 * (x_hat[i] - x[i]) for i in range(self.d_model)]

        # Decoder gradients
        df = [0.0] * self.d_dict
        for j in range(self.d_dict):
            grad_fj = self.l1_coef if f[j] > 0.0 else 0.0
            for i in range(self.d_model):
                grad_fj += dx_hat[i] * self.w_dec[i][j]
                self.w_dec[i][j] -= lr * dx_hat[i] * f[j]
            df[j] = grad_fj if f[j] > 0.0 else 0.0

        # b_dec gradient (from x_hat and -W_enc @ b_dec)
        for i in range(self.d_model):
            db_i = dx_hat[i] - sum(df[j] * self.w_enc[j][i] for j in range(self.d_dict))
            self.b_dec[i] -= lr * db_i

        # Encoder gradients
        for j in range(self.d_dict):
            if df[j] == 0.0:
                continue
            self.b_enc[j] -= lr * df[j]
            for i in range(self.d_model):
                self.w_enc[j][i] -= lr * df[j] * x_centered[i]

        self.normalize_decoder()
        return loss


def logit_lens_trace(
    residual_states: Sequence[Sequence[float]],
    unembed_matrix: Sequence[Sequence[float]],
) -> List[List[float]]:
    """Project each layer's residual vector [d_model] -> softmax probs [V]."""
    probs_per_layer: List[List[float]] = []
    v_size = len(unembed_matrix[0])
    d_model = len(unembed_matrix)
    for h in residual_states:
        logits = [
            sum(h[i] * unembed_matrix[i][v] for i in range(d_model))
            for v in range(v_size)
        ]
        probs_per_layer.append(softmax(logits))
    return probs_per_layer


def activation_patch_trace(
    layer_fns: Sequence[Callable[[Sequence[float]], List[float]]],
    x_clean: Sequence[float],
    x_corrupt: Sequence[float],
    unembed_fn: Callable[[Sequence[float]], List[float]],
    target_idx: int,
    foil_idx: int,
) -> List[float]:
    """Patch each layer's clean residual into the corrupted run; return recovery fraction."""
    # 1. Clean run cache
    clean_states: List[List[float]] = []
    h = list(x_clean)
    for fn in layer_fns:
        h = fn(h)
        clean_states.append(h)
    clean_logits = unembed_fn(h)
    clean_diff = clean_logits[target_idx] - clean_logits[foil_idx]

    # 2. Corrupt baseline
    h_c = list(x_corrupt)
    for fn in layer_fns:
        h_c = fn(h_c)
    corrupt_logits = unembed_fn(h_c)
    corrupt_diff = corrupt_logits[target_idx] - corrupt_logits[foil_idx]

    denom = clean_diff - corrupt_diff
    recoveries: List[float] = []
    for patch_layer in range(len(layer_fns)):
        h_p = list(x_corrupt)
        for idx, fn in enumerate(layer_fns):
            h_p = clean_states[idx][:] if idx == patch_layer else fn(h_p)
        patched_logits = unembed_fn(h_p)
        patched_diff = patched_logits[target_idx] - patched_logits[foil_idx]
        recoveries.append((patched_diff - corrupt_diff) / denom if abs(denom) > 1e-9 else 0.0)
    return recoveries


def main() -> None:
    xs, _ = make_superposition_data(num_samples=300)
    sae = SparseAutoencoderPure(d_model=2, d_dict=8, l1_coef=0.04, seed=1)

    init_loss = sum(sae.forward(x)[2] for x in xs[:50]) / 50
    for _epoch in range(25):
        for x in xs:
            sae.train_step(x, lr=0.015)
    final_loss = sum(sae.forward(x)[2] for x in xs[:50]) / 50
    avg_active = sum(
        sum(1 for v in sae.forward(x)[1] if v > 1e-4) for x in xs[:50]
    ) / 50
    print(f"SAE Loss: {init_loss:.4f} -> {final_loss:.4f} | Avg active latents (L0): {avg_active:.2f}/8")

    # Logit Lens + Activation Patching on a 3-layer residual model (d_model=2, vocab=2)
    # Layer 1 writes the factual direction into residual stream!
    l0 = lambda h: [h[0] * 0.5, h[1] * 0.5]
    l1_clean_gate = lambda h: [h[0] + (1.5 if h[0] > 0.3 else -1.5), h[1]]
    l2 = lambda h: [h[0] * 1.1, h[1] * 0.9]
    layers = [l0, l1_clean_gate, l2]

    # Collect clean residual states
    h = [1.0, 0.2]
    states = []
    for fn in layers:
        h = fn(h)
        states.append(h)

    w_u = [[1.5, -1.5], [0.2, 0.2]]  # vocab 0 = target, vocab 1 = foil
    lens = logit_lens_trace(states, w_u)
    print("\nLogit Lens P(target) by layer:", [round(p[0], 4) for p in lens])

    recoveries = activation_patch_trace(
        layers,
        x_clean=[1.0, 0.2],
        x_corrupt=[-1.0, 0.2],
        unembed_fn=lambda vec: [
            sum(vec[i] * w_u[i][v] for i in range(2)) for v in range(2)
        ],
        target_idx=0,
        foil_idx=1,
    )
    print("Activation Patching recovery by layer:", [round(r, 4) for r in recoveries])


if __name__ == "__main__":
    main()
