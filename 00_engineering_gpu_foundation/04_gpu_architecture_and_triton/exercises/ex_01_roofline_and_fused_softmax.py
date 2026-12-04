"""Exercises 00.4.1 & 00.4.2 — Roofline Model & Tiled Online Softmax.

Complete the functions below, then run:
  python 00_engineering_gpu_foundation/04_gpu_architecture_and_triton/exercises/verify_ex_01.py
"""

from __future__ import annotations

import math


def roofline_metrics(
    flops: float,
    bytes_hbm: float,
    peak_tflops: float = 989.0,
    hbm_bw_tb_s: float = 3.35,
) -> tuple[float, float, str]:
    """Return (arithmetic_intensity, achievable_tflops, regime) for a kernel.

    `regime` must be "compute-bound" if arithmetic_intensity >= ridge_point,
    otherwise "memory-bound".

    Hint:
      1. arithmetic_intensity = flops / bytes_hbm  (units: FLOPs / Byte)
      2. ridge_point = peak_tflops / hbm_bw_tb_s   (since 10^12 / 10^12 cancels!)
      3. achievable_tflops = min(peak_tflops, arithmetic_intensity * hbm_bw_tb_s)
    """
    raise NotImplementedError("Implement roofline_metrics")


def matmul_and_relu_intensity(
    m: int = 4096,
    n: int = 4096,
    k: int = 4096,
    bytes_per_elem: int = 2,
) -> tuple[float, float]:
    """Return (matmul_intensity, relu_intensity) in FLOPs/Byte for FP16 tensors.

    Hint:
      1. Matmul (M, K) @ (K, N) -> (M, N):
         - FLOPs = 2 * m * n * k  (multiply + add per inner product term)
         - HBM bytes (1 read A, 1 read B, 1 write C) = (m * k + k * n + m * n) * bytes_per_elem
      2. Elementwise ReLU on an (M, N) tensor:
         - FLOPs = 1 * m * n  (one comparison/max per element)
         - HBM bytes (1 read + 1 write) = 2 * m * n * bytes_per_elem
    """
    raise NotImplementedError("Implement matmul_and_relu_intensity")


def tiled_online_softmax(row: list[float], block_size: int) -> list[float]:
    """Compute numerically stable row-wise softmax in SRAM-style tiles of `block_size`.

    Must NOT call `max(row)` on the whole row at once — process `row` in slices
    `row[start : start + block_size]` using online max/sum rescaling:
      1. Initialize `m = -math.inf`, `l = 0.0`.
      2. Pass 1 (over tiles of `block_size`):
           tile_m = max(tile)
           new_m = max(m, tile_m)
           l = l * math.exp(m - new_m) + sum(math.exp(x - new_m) for x in tile)
           m = new_m
      3. Pass 2 (over tiles of `block_size`):
           Write `math.exp(x - m) / l` for each element in the tile.
    """
    raise NotImplementedError("Implement tiled_online_softmax")
