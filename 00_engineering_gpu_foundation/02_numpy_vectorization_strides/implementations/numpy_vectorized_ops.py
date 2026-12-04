"""Production NumPy vectorization, broadcasting, and einsum patterns.

Compares:
  1. Python loops vs 3D broadcasting vs algebraic L2 distance (memory + speed).
  2. Cosine similarity and numerically stable softmax via broadcasting.
  3. Core ML contractions in np.einsum (batch matmul, trace, outer product, QK^T).

If NumPy is not installed in the current environment, prints a clear notice.
"""

from __future__ import annotations

import time

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False


def pairwise_l2_loop(x: "np.ndarray", y: "np.ndarray") -> "np.ndarray":
    n, d = x.shape
    m = y.shape[0]
    out = np.empty((n, m), dtype=x.dtype)
    for i in range(n):
        for j in range(m):
            diff = 0.0
            for k in range(d):
                delta = x[i, k] - y[j, k]
                diff += delta * delta
            out[i, j] = diff
    return out


def pairwise_l2_3d_broadcast(x: "np.ndarray", y: "np.ndarray") -> "np.ndarray":
    """Allocates an O(N * M * D) temporary tensor -- OOMs at large N, D."""
    diff = x[:, None, :] - y[None, :, :]
    return np.sum(diff * diff, axis=-1)


def pairwise_l2_algebraic(x: "np.ndarray", y: "np.ndarray") -> "np.ndarray":
    """O(N * M) memory using ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x y^T."""
    x_sq = np.sum(x * x, axis=1, keepdims=True)   # (N, 1)
    y_sq = np.sum(y * y, axis=1, keepdims=True).T # (1, M)
    sq_dists = x_sq + y_sq - 2.0 * (x @ y.T)
    return np.maximum(sq_dists, 0.0)


def cosine_similarity_matrix(x: "np.ndarray", y: "np.ndarray", eps: float = 1e-8) -> "np.ndarray":
    x_norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)
    y_norm = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), eps)
    return x_norm @ y_norm.T


def stable_softmax(logits: "np.ndarray", axis: int = -1) -> "np.ndarray":
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def einsum_examples() -> None:
    rng = np.random.default_rng(42)
    a = rng.standard_normal((4, 8, 16), dtype=np.float32)
    b = rng.standard_normal((4, 16, 10), dtype=np.float32)
    bmm = np.einsum("bij,bjk->bik", a, b)
    assert np.allclose(bmm, a @ b, atol=1e-5)

    m = rng.standard_normal((6, 6), dtype=np.float32)
    tr = np.einsum("ii->", m)
    assert np.allclose(tr, np.trace(m))

    u = rng.standard_normal((5,), dtype=np.float32)
    v = rng.standard_normal((7,), dtype=np.float32)
    outer = np.einsum("i,j->ij", u, v)
    assert np.allclose(outer, np.outer(u, v))

    # Multi-head attention scores: (batch, heads, seq_q, d_k) x (batch, heads, seq_k, d_k) -> (b, h, q, k)
    q = rng.standard_normal((2, 8, 32, 64), dtype=np.float32)
    k = rng.standard_normal((2, 8, 32, 64), dtype=np.float32)
    scores = np.einsum("bhqd,bhkd->bhqk", q, k)
    assert scores.shape == (2, 8, 32, 32)
    print("All einsum checks passed! QK^T shape:", scores.shape)


def benchmark() -> None:
    if not HAS_NUMPY:
        print("NumPy is not installed in this Python environment.")
        print("Install it with `pip install numpy` to run live C/SIMD benchmarks.")
        return

    rng = np.random.default_rng(0)
    # Small size for loop comparison
    xs = rng.standard_normal((120, 64), dtype=np.float32)
    ys = rng.standard_normal((120, 64), dtype=np.float32)

    t0 = time.perf_counter()
    d_loop = pairwise_l2_loop(xs, ys)
    t_loop = time.perf_counter() - t0

    t0 = time.perf_counter()
    d_alg = pairwise_l2_algebraic(xs, ys)
    t_alg = time.perf_counter() - t0

    assert np.allclose(d_loop, d_alg, atol=1e-3)
    print(f"120x64 pairwise L2: loop={t_loop*1000:.2f} ms | algebraic={t_alg*1000:.3f} ms | speedup={t_loop/max(t_alg, 1e-9):.1f}x")

    # Larger size showing 3D broadcast vs algebraic memory difference
    xl = rng.standard_normal((1500, 256), dtype=np.float32)
    yl = rng.standard_normal((1500, 256), dtype=np.float32)
    t0 = time.perf_counter()
    d_3d = pairwise_l2_3d_broadcast(xl, yl)
    t_3d = time.perf_counter() - t0

    t0 = time.perf_counter()
    d_alg_l = pairwise_l2_algebraic(xl, yl)
    t_alg_l = time.perf_counter() - t0
    assert np.allclose(d_3d, d_alg_l, atol=1e-2)
    print(
        f"1500x256 pairwise L2: 3D-broadcast={t_3d*1000:.1f} ms (~{1500*1500*256*4/1e6:.0f} MB temp) "
        f"| algebraic={t_alg_l*1000:.1f} ms (~{1500*1500*4/1e6:.1f} MB)"
    )

    einsum_examples()


if __name__ == "__main__":
    benchmark()
