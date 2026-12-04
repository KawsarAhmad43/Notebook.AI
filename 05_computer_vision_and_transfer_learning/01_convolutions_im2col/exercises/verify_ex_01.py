"""Verification script for Exercise 05.1.1 (im2col Conv2d)."""

from __future__ import annotations

import numpy as np

from ex_01_im2col_conv2d import (
    compute_output_dims,
    conv2d_im2col_forward,
    im2col_2d,
)


def _naive_conv2d_ref(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    stride: int,
    padding: int,
    dilation: int,
) -> np.ndarray:
    """Pure NumPy reference loop for verification when PyTorch is absent."""
    n, c_in, h, w = x.shape
    c_out, _, k_h, k_w = weight.shape
    h_out = (h + 2 * padding - dilation * (k_h - 1) - 1) // stride + 1
    w_out = (w + 2 * padding - dilation * (k_w - 1) - 1) // stride + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    out = np.zeros((n, c_out, h_out, w_out), dtype=x.dtype)
    for b in range(n):
        for oc in range(c_out):
            for oh in range(h_out):
                for ow in range(w_out):
                    hs = oh * stride
                    ws = ow * stride
                    patch = x_pad[
                        b,
                        :,
                        hs : hs + dilation * k_h : dilation,
                        ws : ws + dilation * k_w : dilation,
                    ]
                    val = np.sum(patch * weight[oc])
                    if bias is not None:
                        val += bias[oc]
                    out[b, oc, oh, ow] = val
    return out


def run_tests() -> None:
    # 1. Output dimension checks
    assert compute_output_dims(32, 32, 3, 3, stride=1, padding=1, dilation=1) == (32, 32)
    assert compute_output_dims(32, 32, 3, 3, stride=1, padding=1, dilation=2) == (30, 30)
    assert compute_output_dims(8, 8, 3, 3, stride=2, padding=1, dilation=1) == (4, 4)

    # 2. im2col shape check
    rng = np.random.default_rng(123)
    x_dummy = rng.standard_normal((2, 3, 6, 6), dtype=np.float32)
    cols, h_out, w_out = im2col_2d(x_dummy, 3, 3, stride=1, padding=0, dilation=1)
    assert (h_out, w_out) == (4, 4)
    assert cols.shape == (2 * 4 * 4, 3 * 3 * 3), f"Unexpected cols shape: {cols.shape}"

    # 3. Full Conv2d numerical check
    configs = [
        {"n": 2, "c_in": 3, "c_out": 5, "h": 10, "w": 10, "k": 3, "s": 1, "p": 1, "d": 1},
        {"n": 2, "c_in": 4, "c_out": 7, "h": 11, "w": 9, "k": 3, "s": 2, "p": 1, "d": 1},
        {"n": 1, "c_in": 3, "c_out": 4, "h": 12, "w": 12, "k": 3, "s": 1, "p": 2, "d": 2},
    ]

    has_torch = False
    try:
        import torch
        import torch.nn.functional as F

        has_torch = True
    except ImportError:
        pass

    for idx, cfg in enumerate(configs):
        x = rng.standard_normal((cfg["n"], cfg["c_in"], cfg["h"], cfg["w"]), dtype=np.float32)
        w = rng.standard_normal((cfg["c_out"], cfg["c_in"], cfg["k"], cfg["k"]), dtype=np.float32)
        b = rng.standard_normal((cfg["c_out"],), dtype=np.float32)

        y_user = conv2d_im2col_forward(
            x, w, b, stride=cfg["s"], padding=cfg["p"], dilation=cfg["d"]
        )
        y_ref = _naive_conv2d_ref(
            x, w, b, stride=cfg["s"], padding=cfg["p"], dilation=cfg["d"]
        )
        assert y_user.shape == y_ref.shape, f"Shape mismatch: {y_user.shape} vs {y_ref.shape}"
        assert np.allclose(y_user, y_ref, atol=1e-5), f"Value mismatch on config {idx}"

        if has_torch:
            y_torch = F.conv2d(
                torch.from_numpy(x),
                torch.from_numpy(w),
                torch.from_numpy(b),
                stride=cfg["s"],
                padding=cfg["p"],
                dilation=cfg["d"],
            ).numpy()
            assert np.allclose(y_user, y_torch, atol=1e-5), f"PyTorch mismatch on config {idx}"

    print("ALL TESTS PASSED for Ex 05.1.1 (im2col Conv2d)!")


if __name__ == "__main__":
    run_tests()
