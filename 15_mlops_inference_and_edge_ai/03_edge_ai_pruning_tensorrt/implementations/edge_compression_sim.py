"""
Edge AI Compression, Fusion & QAT Simulator (Pure Python).

Demonstrates:
1. 2:4 Structured Sparsity Pruning (keep top-2 magnitudes per 4-element block).
2. Exact Conv + BatchNorm Weight Folding (with numerical equivalence check).
3. Quantization-Aware Training (QAT) Straight-Through Estimator (STE) forward & backward.
4. MinMax vs Percentile INT8 Activation Calibration under outliers.
"""

import math
import random


def prune_2_4_structured(weights: list[float]) -> list[float]:
    """
    Apply 2:4 structured sparsity: in every contiguous block of 4 weights,
    keep the 2 largest-magnitude weights and zero out the other 2.
    """
    if len(weights) % 4 != 0:
        raise ValueError("Weight length must be divisible by 4 for 2:4 pruning.")
    pruned = list(weights)
    for i in range(0, len(pruned), 4):
        block = pruned[i : i + 4]
        # Indices of the 2 smallest magnitudes -> set to 0.0
        sorted_idx = sorted(range(4), key=lambda k: abs(block[k]))
        pruned[i + sorted_idx[0]] = 0.0
        pruned[i + sorted_idx[1]] = 0.0
    return pruned


def fold_conv_and_batchnorm(
    w: list[float],
    b: list[float],
    gamma: list[float],
    beta: list[float],
    running_mean: list[float],
    running_var: list[float],
    eps: float = 1e-5,
) -> tuple[list[float], list[float]]:
    """
    Fold 1D/channel-wise linear/Conv weights (1 weight per output channel for demo)
    and BatchNorm parameters into a single (w_folded, b_folded).
    """
    w_folded = []
    b_folded = []
    for wi, bi, gi, betai, mui, vari in zip(w, b, gamma, beta, running_mean, running_var):
        scale = gi / math.sqrt(vari + eps)
        w_folded.append(wi * scale)
        b_folded.append((bi - mui) * scale + betai)
    return w_folded, b_folded


def ste_fake_quantize(
    x: list[float],
    grad_out: list[float],
    scale: float,
    q_min: int = -127,
    q_max: int = 127,
) -> tuple[list[float], list[float]]:
    """
    Symmetric INT8 Fake-Quantization forward pass + Straight-Through Estimator (STE) backward.
    Returns (x_hat, grad_in).
    """
    x_hat = []
    grad_in = []
    low_clip = q_min * scale
    high_clip = q_max * scale
    for xi, gi in zip(x, grad_out):
        q = max(q_min, min(q_max, round(xi / scale)))
        x_hat.append(q * scale)
        # STE: pass gradient through unchanged inside [low_clip, high_clip], else 0
        grad_in.append(gi if (low_clip <= xi <= high_clip) else 0.0)
    return x_hat, grad_in


def calibrate_int8_scale(activations: list[float], percentile: float = 100.0) -> float:
    """Compute symmetric INT8 scale using MinMax (100%) or Percentile (e.g. 99.5%)."""
    abs_vals = sorted(abs(a) for a in activations)
    idx = min(len(abs_vals) - 1, max(0, int(math.ceil((percentile / 100.0) * len(abs_vals))) - 1))
    amax = max(abs_vals[idx], 1e-8)
    return amax / 127.0


def main() -> None:
    print("=== 1. 2:4 Structured Pruning ===")
    w = [0.82, -0.04, 0.11, -0.95, 0.12, 0.55, -0.02, 0.44]
    p = prune_2_4_structured(w)
    print("  Original:", w)
    print("  2:4     :", p)

    print("\n=== 2. Conv + BatchNorm Folding Equivalence ===")
    w_c, b_c = [1.5, -0.8], [0.1, -0.2]
    gamma, beta = [2.0, 0.5], [0.3, -0.1]
    mean, var = [0.4, -0.5], [1.2, 0.9]
    wf, bf = fold_conv_and_batchnorm(w_c, b_c, gamma, beta, mean, var)
    x_test = [2.3, -1.7]
    # Unfolded: Conv -> BN
    unfolded = [
        gamma[i] * ((w_c[i] * x_test[i] + b_c[i]) - mean[i]) / math.sqrt(var[i] + 1e-5) + beta[i]
        for i in range(2)
    ]
    folded = [wf[i] * x_test[i] + bf[i] for i in range(2)]
    max_diff = max(abs(a - b) for a, b in zip(unfolded, folded))
    print(f"  Max diff between unfolded and folded: {max_diff:.2e}")

    print("\n=== 3. STE QAT Fake-Quantize Forward & Backward ===")
    x_qat = [-2.0, -0.33, 0.48, 3.5]
    g_out = [1.0, 1.0, 1.0, 1.0]
    x_hat, g_in = ste_fake_quantize(x_qat, g_out, scale=0.02, q_min=-127, q_max=127)
    print("  x_qat :", x_qat)
    print("  x_hat :", [round(v, 4) for v in x_hat])
    print("  g_in  :", g_in, "(3.5 clipped -> grad=0.0)")

    print("\n=== 4. MinMax vs Percentile Calibration under Outliers ===")
    rng = random.Random(12)
    acts = [rng.gauss(0.0, 0.5) for _ in range(999)] + [50.0]  # 1 extreme outlier
    s_minmax = calibrate_int8_scale(acts, percentile=100.0)
    s_pct = calibrate_int8_scale(acts, percentile=99.9)
    normal_vals = acts[:-1]
    for name, s in [("MinMax (100%)", s_minmax), ("Percentile (99.9%)", s_pct)]:
        xq, _ = ste_fake_quantize(normal_vals, [1.0] * len(normal_vals), scale=s)
        mse = sum((a - b) ** 2 for a, b in zip(normal_vals, xq)) / len(normal_vals)
        print(f"  {name:<20}: scale={s:.4f} | Normal-range MSE={mse:.2e}")


if __name__ == "__main__":
    main()
