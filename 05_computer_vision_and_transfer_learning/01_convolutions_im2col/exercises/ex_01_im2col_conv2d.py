"""
Exercise 05.1.1: Implement Conv2d via im2col + GEMM in NumPy.

Complete the TODOs below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import numpy as np


def compute_output_dims(
    h_in: int,
    w_in: int,
    k_h: int,
    k_w: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> tuple[int, int]:
    """
    TODO 1: Compute (h_out, w_out) using the dilated convolution formula:
      h_out = floor((h_in + 2*padding - dilation*(k_h - 1) - 1) / stride) + 1
    Raise ValueError if h_out <= 0 or w_out <= 0.
    """
    # Hint: Use integer floor division `//`
    raise NotImplementedError("Implement compute_output_dims")


def im2col_2d(
    x: np.ndarray,
    k_h: int,
    k_w: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> tuple[np.ndarray, int, int]:
    """
    TODO 2: Lower x of shape (N, C_in, H, W) into a 2D matrix `cols`
    of shape (N * H_out * W_out, C_in * k_h * k_w), and return (cols, h_out, w_out).

    Step-by-step hints:
      1. Call compute_output_dims to get h_out, w_out.
      2. If padding > 0, zero-pad H and W axes of x using np.pad.
      3. Either use vectorized index arrays (i0, j0, i1, j1) or loop over
         (n, h_out, w_out) to extract each (C_in, k_h, k_w) patch and flatten it.
         (Vectorized indexing is preferred; both pass the verifier.)
    """
    raise NotImplementedError("Implement im2col_2d")


def conv2d_im2col_forward(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> np.ndarray:
    """
    TODO 3: Compute 2D convolution using im2col_2d + matrix multiplication.

    Args:
        x: (N, C_in, H, W)
        weight: (C_out, C_in, k_h, k_w)
        bias: optional (C_out,)
    Returns:
        out: (N, C_out, H_out, W_out)

    Step-by-step hints:
      1. Call im2col_2d to get cols of shape (N * H_out * W_out, C_in * k_h * k_w).
      2. Reshape weight to (C_out, -1) and transpose to (C_in * k_h * k_w, C_out).
      3. Multiply: out_col = cols @ w_col. Add bias[None, :] if bias is not None.
      4. Reshape out_col to (N, H_out, W_out, C_out) and transpose(0, 3, 1, 2).
    """
    raise NotImplementedError("Implement conv2d_im2col_forward")
