"""
Exercise 04.5.1 — FP16 vs BF16 Range, Activation Checkpointing & AMP Config

Your task:
1. Complete `needs_grad_scaler(precision)` -> True only for 'fp16', False for 'bf16'/'fp32'.
2. Complete `simulate_bf16_truncation(val)` -> mask lower 16 bits of IEEE-754 float32.
3. Complete `estimate_activation_vram_mb(num_layers, act_mb_per_layer, use_checkpointing, dtype_bytes)`
   using O(L) for standard backprop and O(2 * sqrt(L)) for optimal checkpointing.

Run verification with:
    python 04_deep_learning_and_model_making/05_mixed_precision_and_compile/exercises/verify_ex_01.py
"""

from __future__ import annotations
import math
import struct


def needs_grad_scaler(precision: str) -> bool:
    """Return True if GradScaler is required (fp16), False for bf16 or fp32."""
    # TODO 1: Return True iff precision.lower() == "fp16"
    raise NotImplementedError("Complete TODO 1 in needs_grad_scaler")


def simulate_bf16_truncation(val: float) -> float:
    """
    Convert Python float -> IEEE-754 binary32 uint32, zero out lower 16 mantissa bits
    (bits & 0xFFFF0000), and unpack back to float.
    """
    # TODO 2: Implement binary32 -> BF16 truncation using struct.pack/unpack
    raise NotImplementedError("Complete TODO 2 in simulate_bf16_truncation")


def estimate_activation_vram_mb(
    num_layers: int,
    act_mb_per_layer_fp32: float,
    use_checkpointing: bool,
    dtype: str = "bf16",
) -> float:
    """
    Estimate peak activation VRAM (MB):
    - Precision multiplier: 0.5 for 'bf16'/'fp16', 1.0 for 'fp32'.
    - Without checkpointing: num_layers * per_layer_mb
    - With optimal sqrt(L) checkpointing:
      seg = max(1, round(math.sqrt(num_layers)))
      peak_layers = math.ceil(num_layers / seg) + seg
      return peak_layers * per_layer_mb
    """
    # TODO 3: Implement activation VRAM estimation
    raise NotImplementedError("Complete TODO 3 in estimate_activation_vram_mb")
