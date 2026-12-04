"""From-scratch strided array simulator (pure Python, zero dependencies).

Demonstrates how NumPy and PyTorch represent N-dimensional tensors on top of a
flat 1D memory buffer using:
  - shape: tuple of dimension sizes
  - strides: tuple of element steps per dimension
  - offset: starting index into the flat 1D buffer

Because transpose and slicing only mutate (shape, strides, offset), they run in
O(1) time with zero data copies.
"""

from __future__ import annotations

import math
from typing import Iterable


def compute_c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Row-major (C-order) strides in elements: last axis has stride 1."""
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def compute_f_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Column-major (Fortran-order) strides in elements: first axis has stride 1."""
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(1, len(shape)):
        strides[i] = strides[i - 1] * shape[i - 1]
    return tuple(strides)


def broadcast_shapes(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...]:
    """Apply NumPy right-to-left broadcasting rules."""
    nd = max(len(shape_a), len(shape_b))
    pa = (1,) * (nd - len(shape_a)) + shape_a
    pb = (1,) * (nd - len(shape_b)) + shape_b
    out: list[int] = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"Incompatible shapes for broadcasting: {shape_a} vs {shape_b}")
    return tuple(out)


class StridedArray:
    """Minimal N-D array backed by a shared flat Python list."""

    def __init__(
        self,
        buffer: list[float],
        shape: tuple[int, ...],
        strides: tuple[int, ...] | None = None,
        offset: int = 0,
    ) -> None:
        self.buffer = buffer
        self.shape = shape
        self.strides = strides if strides is not None else compute_c_strides(shape)
        self.offset = offset

    @classmethod
    def arange(cls, total: int, shape: tuple[int, ...], order: str = "C") -> "StridedArray":
        if math.prod(shape) != total:
            raise ValueError(f"Cannot reshape {total} elements into {shape}")
        buf = [float(i) for i in range(total)]
        strides = compute_c_strides(shape) if order == "C" else compute_f_strides(shape)
        return cls(buf, shape, strides, offset=0)

    def flat_index(self, indices: tuple[int, ...]) -> int:
        if len(indices) != len(self.shape):
            raise IndexError(f"Expected {len(self.shape)} indices, got {len(indices)}")
        idx = self.offset
        for i, s, dim in zip(indices, self.strides, self.shape):
            if not (0 <= i < dim):
                raise IndexError(f"Index {i} out of bounds for axis size {dim}")
            idx += i * s
        return idx

    def get(self, *indices: int) -> float:
        return self.buffer[self.flat_index(indices)]

    def is_c_contiguous(self) -> bool:
        return self.strides == compute_c_strides(self.shape)

    def transpose(self) -> "StridedArray":
        """O(1) zero-copy view: reverses shape and strides, shares the same buffer."""
        return StridedArray(
            buffer=self.buffer,
            shape=self.shape[::-1],
            strides=self.strides[::-1],
            offset=self.offset,
        )

    def slice_dim0(self, start: int, stop: int, step: int = 1) -> "StridedArray":
        """O(1) zero-copy slice along axis 0."""
        new_len = max(0, (stop - start + step - 1) // step)
        new_offset = self.offset + start * self.strides[0]
        new_strides = (self.strides[0] * step,) + self.strides[1:]
        new_shape = (new_len,) + self.shape[1:]
        return StridedArray(self.buffer, new_shape, new_strides, new_offset)

    def to_nested_list(self) -> list:
        if len(self.shape) == 1:
            return [self.get(i) for i in range(self.shape[0])]
        if len(self.shape) == 2:
            return [[self.get(i, j) for j in range(self.shape[1])] for i in range(self.shape[0])]
        raise ValueError("to_nested_list supports 1D and 2D arrays in this demo")


def pairwise_l2_algebraic(x: list[list[float]], y: list[list[float]]) -> list[list[float]]:
    """Compute ||x_i - y_j||^2 without allocating a 3D (N, M, D) intermediate.

    Uses: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * (x @ y^T)
    Clamps tiny negative floating-point noise to 0.0.
    """
    n, d = len(x), len(x[0])
    m = len(y)
    x_sq = [sum(v * v for v in row) for row in x]
    y_sq = [sum(v * v for v in row) for row in y]

    out: list[list[float]] = []
    for i in range(n):
        row_out: list[float] = []
        for j in range(m):
            dot = sum(x[i][k] * y[j][k] for k in range(d))
            val = x_sq[i] + y_sq[j] - 2.0 * dot
            row_out.append(0.0 if val < 0.0 else val)
        out.append(row_out)
    return out


def demo() -> None:
    arr = StridedArray.arange(12, (3, 4), order="C")
    print("Original (3, 4) C-order:")
    print("  shape:", arr.shape, "strides:", arr.strides, "contiguous:", arr.is_c_contiguous())
    print("  data:", arr.to_nested_list())

    t = arr.transpose()
    print("\nTransposed (4, 3) zero-copy view:")
    print("  shares buffer?", t.buffer is arr.buffer)
    print("  shape:", t.shape, "strides:", t.strides, "contiguous:", t.is_c_contiguous())
    print("  element (2, 1) offset:", t.flat_index((2, 1)), "value:", t.get(2, 1))

    s = arr.slice_dim0(1, 3)
    print("\nSliced rows [1:3] zero-copy view:")
    print("  shape:", s.shape, "strides:", s.strides, "offset:", s.offset)
    print("  data:", s.to_nested_list())

    print("\nBroadcast (5000, 1, 256) + (1, 5000, 256) ->", broadcast_shapes((5000, 1, 256), (1, 5000, 256)))

    pts = [[0.0, 0.0], [3.0, 4.0]]
    print("Pairwise L2^2:", pairwise_l2_algebraic(pts, pts))


if __name__ == "__main__":
    demo()
