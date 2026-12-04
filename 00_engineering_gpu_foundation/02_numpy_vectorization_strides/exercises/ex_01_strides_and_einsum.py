"""Exercise 00.2.1 & 00.2.2 — Strides, Memory-Safe Pairwise L2, and Einsum.

Complete the functions below, then run:
  python 00_engineering_gpu_foundation/02_numpy_vectorization_strides/exercises/verify_ex_01.py
"""

from __future__ import annotations


def compute_offset(indices: tuple[int, ...], strides: tuple[int, ...], base_offset: int = 0) -> int:
    """Return the flat buffer index for `indices` given `strides` and `base_offset`.

    Hint:
      offset = base_offset + sum(i * s for i, s in zip(indices, strides))
    """
    raise NotImplementedError("Implement compute_offset")


def transpose_2d_metadata(
    shape: tuple[int, int],
    strides: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int], bool]:
    """Return (new_shape, new_strides, is_c_contiguous) after a 2D transpose.

    Hint:
      1. Transposing a 2D array swaps both `shape` and `strides`: (shape[1], shape[0]), (strides[1], strides[0]).
      2. A 2D array with shape (R, C) is C-contiguous if and only if
         new_strides == (C, 1) (assuming R > 1 and C > 1; more generally
         new_strides[1] == 1 and new_strides[0] == C).
    """
    raise NotImplementedError("Implement transpose_2d_metadata")


def estimate_l2_memory_bytes(n: int, m: int, d: int, bytes_per_float: int = 4) -> tuple[int, int]:
    """Return (naive_3d_bytes, algebraic_2d_bytes) for pairwise L2 between (N, D) and (M, D).

    Hint:
      1. Naive 3D broadcasting `x[:, None, :] - y[None, :, :]` creates an intermediate
         tensor of shape (N, M, D) -> `n * m * d * bytes_per_float` bytes.
      2. Algebraic expansion `||x||^2 + ||y||^2 - 2 x y^T` creates an output matrix
         of shape (N, M) -> `n * m * bytes_per_float` bytes (ignoring tiny 1D norm vectors).
    """
    raise NotImplementedError("Implement estimate_l2_memory_bytes")


def pairwise_l2_algebraic(x: list[list[float]], y: list[list[float]]) -> list[list[float]]:
    """Compute squared L2 distance matrix (N x M) using ||x||^2 + ||y||^2 - 2 x y^T.

    Hint:
      1. Precompute row squared norms: x_sq[i] = sum(v*v for v in x[i]) and same for y_sq[j].
      2. For each (i, j), compute dot = sum(x[i][k] * y[j][k] for k in range(D)).
      3. val = x_sq[i] + y_sq[j] - 2.0 * dot.
      4. Clamp negative floating-point noise: `0.0 if val < 0.0 else val`.
    """
    raise NotImplementedError("Implement pairwise_l2_algebraic")


def einsum_specs() -> dict[str, str]:
    """Return exact einsum equation strings for four standard ML contractions.

    Keys required:
      - "batch_matmul": (B, I, J) and (B, J, K) -> (B, I, K)
      - "trace":        (N, N) -> scalar ()
      - "outer":        (I,) and (J,) -> (I, J)
      - "qk_transpose": (B, H, Q, D) and (B, H, K, D) -> (B, H, Q, K)

    Hint:
      For "qk_transpose", both Q and K share the head dimension `d` on their last axis,
      so the equation is `"bhqd,bhkd->bhqk"`.
    """
    raise NotImplementedError("Implement einsum_specs")
