"""
30-layer activation variance monitor (pure Python, zero external dependencies).
Compares N(0, 1), Xavier (1/fan_in), and Kaiming (2/fan_in) on ReLU networks,
plus residual stream variance with and without 1/sqrt(2L) scaling.
"""

from __future__ import annotations
import math
import random
from typing import List


def variance(vec: List[float]) -> float:
    n = len(vec)
    mean = sum(vec) / n
    return sum((v - mean) ** 2 for v in vec) / n


def second_moment(vec: List[float]) -> float:
    return sum(v * v for v in vec) / len(vec)


def run_mlp_variance_probe(
    init_name: str,
    init_std: float,
    width: int = 128,
    num_layers: int = 30,
    use_relu: bool = True,
    seed: int = 42,
) -> List[float]:
    rng = random.Random(seed)
    x = [rng.gauss(0.0, 1.0) for _ in range(width)]
    moments = [second_moment(x)]

    for _ in range(num_layers):
        next_x: List[float] = []
        for _ in range(width):
            dot = sum(xi * rng.gauss(0.0, init_std) for xi in x)
            next_x.append(max(0.0, dot) if use_relu else dot)
        x = next_x
        m = second_moment(x)
        moments.append(m)
        if math.isinf(m) or math.isnan(m) or m > 1e12:
            break
    return moments


def run_residual_probe(num_blocks: int = 32, width: int = 64, scale_by_depth: bool = True) -> float:
    """Simulate x_{l+1} = x_l + scale * f_l(x_l) where f_l outputs unit-variance features."""
    rng = random.Random(7)
    x = [rng.gauss(0.0, 1.0) for _ in range(width)]
    branch_scale = (1.0 / math.sqrt(2.0 * num_blocks)) if scale_by_depth else 1.0

    for _ in range(num_blocks):
        # Simulate two residual sub-branches per block (e.g., Attention + MLP)
        for _ in range(2):
            branch = [rng.gauss(0.0, 1.0) for _ in range(width)]
            x = [xi + branch_scale * bi for xi, bi in zip(x, branch)]
    return variance(x)


def main() -> None:
    width = 128
    layers = 30
    configs = [
        ("N(0, 1.0)  [Explodes]", 1.0),
        ("Xavier     [Collapses]", math.sqrt(1.0 / width)),
        ("Kaiming    [Preserved]", math.sqrt(2.0 / width)),
    ]

    print(f"=== 30-Layer ReLU Second-Moment Probe (width={width}) ===")
    for name, std in configs:
        moments = run_mlp_variance_probe(name, std, width=width, num_layers=layers)
        L1 = f"{moments[1]:.3e}" if len(moments) > 1 else "N/A"
        L10 = f"{moments[10]:.3e}" if len(moments) > 10 else "OVERFLOW"
        L30 = f"{moments[30]:.3e}" if len(moments) > 30 else "OVERFLOW"
        print(f"{name:24s} | L1={L1:10s} | L10={L10:10s} | L30={L30:10s}")

    print("\n=== 32-Block Residual Stream Variance ===")
    unscaled = run_residual_probe(num_blocks=32, scale_by_depth=False)
    scaled = run_residual_probe(num_blocks=32, scale_by_depth=True)
    print(f"Unscaled residual stream Var(x_32)        = {unscaled:.2f} (expected ~65.0)")
    print(f"1/sqrt(2L) scaled residual Var(x_32)      = {scaled:.2f} (expected ~2.0)")


if __name__ == "__main__":
    main()
