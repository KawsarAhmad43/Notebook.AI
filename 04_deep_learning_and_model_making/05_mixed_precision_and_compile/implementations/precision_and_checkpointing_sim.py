"""
Pure-Python IEEE-754 FP16 vs BF16 bit-level simulator and
Activation Checkpointing O(L) -> O(sqrt(L)) VRAM/Compute analyzer.
"""

from __future__ import annotations
import math
import struct
from typing import Tuple


def fp32_to_bf16_sim(val: float) -> float:
    """Truncate a Python float (via binary32) to BF16 (8 exp, 7 mantissa bits)."""
    packed = struct.pack(">f", val)
    bits = struct.unpack(">I", packed)[0]
    # Round-to-nearest-even (simplified: mask lower 16 mantissa bits)
    bf16_bits = bits & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", bf16_bits))[0]


def fp16_clamp_sim(val: float) -> float:
    """Simulate IEEE-754 FP16 dynamic range limits (5 exp, 10 mantissa)."""
    fp16_max = 65504.0
    fp16_min_normal = 2.0 ** -14  # ~6.1035e-5
    if abs(val) > fp16_max:
        return math.copysign(float("inf"), val)
    if 0.0 < abs(val) < fp16_min_normal:
        return 0.0
    return val


def checkpointing_cost_model(
    num_layers: int, act_mb_per_layer: float, segment_size: int | None = None
) -> Tuple[float, float]:
    """
    Returns (peak_activation_mb, compute_multiplier).
    - No checkpointing: segment_size = 1? No, saving all L layers -> L * act_mb, compute = 1.0x.
    - Optimal checkpointing: segment_size = round(sqrt(L)) -> ~2 * sqrt(L) * act_mb, compute ~ 1.33x.
    """
    if segment_size is None:
        segment_size = max(1, round(math.sqrt(num_layers)))
    num_checkpoints = math.ceil(num_layers / segment_size)
    # Peak VRAM = boundary checkpoints + in-flight activations of one segment
    peak_mb = (num_checkpoints + segment_size) * act_mb_per_layer
    # Backward recomputes one extra forward pass per segment (forward=1, backward=2 -> +1 = 4/3 = 1.33x)
    compute_mult = 1.0 + (1.0 / 3.0)
    return peak_mb, compute_mult


def main() -> None:
    print("=== IEEE-754 FP16 vs BF16 Range & Precision ===")
    test_vals = [3.14159265, 1e-6, 70000.0]
    for v in test_vals:
        print(f"input={v:<12g} | FP16={fp16_clamp_sim(v):<12g} | BF16={fp32_to_bf16_sim(v):<12g}")

    print("\n=== Activation Checkpointing VRAM Savings (L=64 layers, 250 MB/layer) ===")
    L, act_mb = 64, 250.0
    standard_mb = L * act_mb
    ckpt_mb, comp = checkpointing_cost_model(L, act_mb)
    print(f"Standard Backprop   : {standard_mb:8.1f} MB | Compute = 1.00x")
    print(f"Checkpointed (k=8)  : {ckpt_mb:8.1f} MB | Compute = {comp:.2f}x ({standard_mb/ckpt_mb:.1f}x VRAM reduction)")


if __name__ == "__main__":
    main()
