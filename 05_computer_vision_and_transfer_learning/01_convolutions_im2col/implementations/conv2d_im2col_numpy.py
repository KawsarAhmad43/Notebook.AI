"""From-scratch Conv2d via im2col + GEMM in NumPy, verified against PyTorch."""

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
    """Compute (H_out, W_out) for a 2D convolution."""
    k_h_eff = dilation * (k_h - 1) + 1
    k_w_eff = dilation * (k_w - 1) + 1
    h_out = (h_in + 2 * padding - k_h_eff) // stride + 1
    w_out = (w_in + 2 * padding - k_w_eff) // stride + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(
            f"Invalid output dimensions ({h_out}, {w_out}) for input ({h_in}, {w_in})."
        )
    return h_out, w_out


def im2col_2d(
    x: np.ndarray,
    k_h: int,
    k_w: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> tuple[np.ndarray, int, int]:
    """
    Lower a 4D tensor (N, C_in, H, W) into a 2D column matrix for GEMM.

    Returns:
        cols: shape (N * H_out * W_out, C_in * k_h * k_w)
        h_out: output height
        w_out: output width
    """
    n, c_in, h_in, w_in = x.shape
    h_out, w_out = compute_output_dims(
        h_in, w_in, k_h, k_w, stride=stride, padding=padding, dilation=dilation
    )

    if padding > 0:
        x_padded = np.pad(
            x,
            pad_width=((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
            constant_values=0.0,
        )
    else:
        x_padded = x

    # Offsets inside a single kernel window (accounting for dilation)
    i0 = np.repeat(np.arange(k_h) * dilation, k_w)
    i0 = np.tile(i0, c_in)  # (C_in * k_h * k_w,)
    j0 = np.tile(np.arange(k_w) * dilation, k_h * c_in)  # (C_in * k_h * k_w,)

    # Top-left starting coordinates of each output patch
    i1 = stride * np.repeat(np.arange(h_out), w_out)  # (H_out * W_out,)
    j1 = stride * np.tile(np.arange(w_out), h_out)    # (H_out * W_out,)

    # Broadcast to gather all patches: (H_out * W_out, C_in * k_h * k_w)
    i = i1[:, None] + i0[None, :]
    j = j1[:, None] + j0[None, :]
    k = np.repeat(np.arange(c_in), k_h * k_w)[None, :]  # (1, C_in * k_h * k_w)

    # cols_3d shape: (N, H_out * W_out, C_in * k_h * k_w)
    cols_3d = x_padded[:, k, i, j]
    cols = cols_3d.reshape(n * h_out * w_out, c_in * k_h * k_w)
    return cols, h_out, w_out


def conv2d_im2col(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> np.ndarray:
    """
    2D convolution via im2col + GEMM.

    Args:
        x: (N, C_in, H, W)
        weight: (C_out, C_in, k_h, k_w)
        bias: optional (C_out,)
    Returns:
        out: (N, C_out, H_out, W_out)
    """
    n = x.shape[0]
    c_out, c_in, k_h, k_w = weight.shape
    if x.shape[1] != c_in:
        raise ValueError(f"Expected {c_in} input channels, got {x.shape[1]}.")

    cols, h_out, w_out = im2col_2d(
        x, k_h, k_w, stride=stride, padding=padding, dilation=dilation
    )

    # Reshape weights to (C_in * k_h * k_w, C_out) for GEMM
    w_col = weight.reshape(c_out, -1).T

    # Single dense matrix multiply
    out_col = cols @ w_col  # (N * H_out * W_out, C_out)
    if bias is not None:
        out_col = out_col + bias[None, :]

    # Reshape back to (N, H_out, W_out, C_out) then transpose to NCHW
    out = out_col.reshape(n, h_out, w_out, c_out).transpose(0, 3, 1, 2)
    return out


def verify_against_pytorch() -> None:
    """Verify im2col Conv2d against torch.nn.Conv2d across multiple configs."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("PyTorch not installed; skipping torch.nn.Conv2d comparison.")
        return

    rng = np.random.default_rng(42)
    configs = [
        {"n": 2, "c_in": 3, "c_out": 8, "h": 12, "w": 12, "k": 3, "s": 1, "p": 1, "d": 1},
        {"n": 2, "c_in": 4, "c_out": 6, "h": 15, "w": 11, "k": 3, "s": 2, "p": 1, "d": 1},
        {"n": 1, "c_in": 3, "c_out": 5, "h": 16, "w": 16, "k": 3, "s": 1, "p": 2, "d": 2},
        {"n": 3, "c_in": 8, "c_out": 4, "h": 9, "w": 9, "k": 1, "s": 1, "p": 0, "d": 1},
    ]

    for idx, cfg in enumerate(configs):
        x_np = rng.standard_normal(
            (cfg["n"], cfg["c_in"], cfg["h"], cfg["w"]), dtype=np.float32
        )
        conv = nn.Conv2d(
            cfg["c_in"],
            cfg["c_out"],
            kernel_size=cfg["k"],
            stride=cfg["s"],
            padding=cfg["p"],
            dilation=cfg["d"],
            bias=True,
        )
        with torch.no_grad():
            y_torch = conv(torch.from_numpy(x_np)).numpy()
            w_np = conv.weight.numpy()
            b_np = conv.bias.numpy()

        y_np = conv2d_im2col(
            x_np, w_np, b_np, stride=cfg["s"], padding=cfg["p"], dilation=cfg["d"]
        )
        max_diff = float(np.max(np.abs(y_np - y_torch)))
        assert np.allclose(y_np, y_torch, atol=1e-5), f"Config {idx} failed: max_diff={max_diff}"
        print(f"Config {idx} passed | shape={y_np.shape} | max_diff={max_diff:.2e}")


if __name__ == "__main__":
    verify_against_pytorch()
