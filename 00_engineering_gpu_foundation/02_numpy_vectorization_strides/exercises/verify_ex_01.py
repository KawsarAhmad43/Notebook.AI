"""Verification suite for Exercises 00.2.1 & 00.2.2."""

from ex_01_strides_and_einsum import (
    compute_offset,
    einsum_specs,
    estimate_l2_memory_bytes,
    pairwise_l2_algebraic,
    transpose_2d_metadata,
)


def _naive_l2_sq(x: list[list[float]], y: list[list[float]]) -> list[list[float]]:
    return [
        [sum((a - b) ** 2 for a, b in zip(row_x, row_y)) for row_y in y]
        for row_x in x
    ]


def main() -> None:
    # 1. Stride offset arithmetic
    # Shape (3, 4) C-order has strides (4, 1)
    assert compute_offset((2, 3), (4, 1), base_offset=0) == 11
    assert compute_offset((1, 2), (4, 1), base_offset=10) == 16

    # 2. Transpose metadata & contiguity
    new_shape, new_strides, is_contig = transpose_2d_metadata((3, 4), (4, 1))
    assert new_shape == (4, 3), f"Expected (4, 3), got {new_shape}"
    assert new_strides == (1, 4), f"Expected (1, 4), got {new_strides}"
    assert is_contig is False, "Transposed (4, 3) with strides (1, 4) is NOT C-contiguous"

    # 3. Memory estimation for 5000 x 256 float32
    naive_b, alg_b = estimate_l2_memory_bytes(5000, 5000, 256, bytes_per_float=4)
    assert naive_b == 5000 * 5000 * 256 * 4, f"Unexpected naive bytes: {naive_b}"
    assert alg_b == 5000 * 5000 * 4, f"Unexpected algebraic bytes: {alg_b}"
    assert naive_b // alg_b == 256

    # 4. Algebraic L2 correctness + negative-zero clamping
    x = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    y = [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]
    got = pairwise_l2_algebraic(x, y)
    ref = _naive_l2_sq(x, y)
    for i in range(len(x)):
        for j in range(len(y)):
            assert abs(got[i][j] - ref[i][j]) < 1e-9, f"Mismatch at ({i},{j}): {got[i][j]} vs {ref[i][j]}"
            assert got[i][j] >= 0.0

    # Identical large vector cancellation test
    big = [[1e6 + 0.1, 1e6 + 0.2]]
    self_dist = pairwise_l2_algebraic(big, big)
    assert self_dist[0][0] == 0.0, f"Self-distance must clamp to 0.0, got {self_dist[0][0]}"

    # 5. Einsum specifications
    specs = einsum_specs()
    expected_keys = {"batch_matmul", "trace", "outer", "qk_transpose"}
    assert set(specs.keys()) == expected_keys, f"Missing keys: {expected_keys - set(specs.keys())}"

    def norm_eq(s: str) -> str:
        return s.replace(" ", "")

    assert norm_eq(specs["batch_matmul"]) == "bij,bjk->bik"
    assert norm_eq(specs["trace"]) == "ii->"
    assert norm_eq(specs["outer"]) == "i,j->ij"
    assert norm_eq(specs["qk_transpose"]) == "bhqd,bhkd->bhqk"

    # Optional live NumPy verification if installed
    try:
        import numpy as np

        rng = np.random.default_rng(0)
        a = rng.standard_normal((2, 3, 4))
        b = rng.standard_normal((2, 4, 5))
        assert np.einsum(specs["batch_matmul"], a, b).shape == (2, 3, 5)
        m = rng.standard_normal((4, 4))
        assert np.allclose(np.einsum(specs["trace"], m), np.trace(m))
        u, v = rng.standard_normal(3), rng.standard_normal(5)
        assert np.allclose(np.einsum(specs["outer"], u, v), np.outer(u, v))
        q = rng.standard_normal((2, 4, 6, 8))
        k = rng.standard_normal((2, 4, 7, 8))
        assert np.einsum(specs["qk_transpose"], q, k).shape == (2, 4, 6, 7)
    except ImportError:
        pass

    print("ALL CHECKS PASSED for Exercises 00.2.1 & 00.2.2!")


if __name__ == "__main__":
    main()
