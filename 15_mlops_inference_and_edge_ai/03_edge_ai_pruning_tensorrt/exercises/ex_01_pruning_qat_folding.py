"""
Exercise 15.3.1 — 2:4 Structured Pruning, Conv+BN Folding & STE QAT.

Complete the 3 functions marked with TODO, then run:
    python verify_ex_01.py
"""

import math


def apply_2_4_mask(weights: list[float]) -> list[float]:
    """
    Apply 2:4 structured sparsity to a 1D list of weights (length divisible by 4).
    In each contiguous 4-element group, keep the 2 weights with largest |w|
    and set the other 2 to 0.0.
    """
    # TODO: Implement 2:4 structured pruning
    raise NotImplementedError("Complete apply_2_4_mask")


def fold_conv_bn_channel(
    w_channel: list[float],
    b_channel: float,
    gamma: float,
    beta: float,
    mean: float,
    var: float,
    eps: float = 1e-5,
) -> tuple[list[float], float]:
    """
    Fold BatchNorm parameters into a single output channel's Conv weights & bias.

    Formulas:
      scale = gamma / sqrt(var + eps)
      w_folded[i] = w_channel[i] * scale
      b_folded    = (b_channel - mean) * scale + beta
    """
    # TODO: Return (w_folded, b_folded)
    raise NotImplementedError("Complete fold_conv_bn_channel")


def ste_quantize_step(
    x: float,
    grad_out: float,
    scale: float,
    q_min: int = -127,
    q_max: int = 127,
) -> tuple[float, float]:
    """
    Single-scalar symmetric Fake-Quantize + Straight-Through Estimator (STE).
    Returns (x_hat, grad_in):
      - q = clamp(round(x / scale), q_min, q_max)
      - x_hat = q * scale
      - grad_in = grad_out if (q_min * scale <= x <= q_max * scale) else 0.0
    """
    # TODO: Return (x_hat, grad_in)
    raise NotImplementedError("Complete ste_quantize_step")
