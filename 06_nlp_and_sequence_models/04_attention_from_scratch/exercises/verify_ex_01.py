"""Automated verification for Exercise 06.4.1 (Scaled Dot-Product Attention)."""

import math
import random
from ex_01_scaled_attention_grad import (
    causal_mask,
    scaled_dot_product_attention,
    softmax_jacobian_norm,
    softmax_stable,
)


def run_tests() -> None:
    # 1. Stable softmax with -inf
    s = softmax_stable([1000.0, 1000.0, -math.inf])
    assert abs(s[0] - 0.5) < 1e-6 and abs(s[1] - 0.5) < 1e-6 and s[2] == 0.0

    # 2. Causal mask prevents future leakage
    Q = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    K = [[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]
    V = [[10.0], [20.0], [999.0]]
    mask = causal_mask(3)
    out, weights = scaled_dot_product_attention(Q, K, V, mask=mask, scale=True)

    # Row 0 can only attend to token 0 -> weight[0] == [1.0, 0.0, 0.0], out[0] == [10.0]
    assert abs(weights[0][0] - 1.0) < 1e-6
    assert weights[0][1] == 0.0 and weights[0][2] == 0.0
    assert abs(out[0][0] - 10.0) < 1e-6
    # Row 1 cannot attend to token 2
    assert weights[1][2] == 0.0
    assert abs(sum(weights[1]) - 1.0) < 1e-6

    # 3. Empirical Softmax saturation proof at d_k=1024
    rng = random.Random(42)
    d_k = 1024
    T = 8
    Q_big = [[rng.gauss(0.0, 1.0) for _ in range(d_k)] for _ in range(T)]
    K_big = [[rng.gauss(0.0, 1.0) for _ in range(d_k)] for _ in range(T)]
    V_big = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(T)]

    _, w_unscaled = scaled_dot_product_attention(Q_big, K_big, V_big, scale=False)
    _, w_scaled = scaled_dot_product_attention(Q_big, K_big, V_big, scale=True)

    jac_unscaled = sum(softmax_jacobian_norm(r) for r in w_unscaled) / T
    jac_scaled = sum(softmax_jacobian_norm(r) for r in w_scaled) / T

    assert jac_unscaled < 0.02, f"Expected saturated unscaled Jacobian < 0.02, got {jac_unscaled}"
    assert jac_scaled > 0.25, f"Expected healthy scaled Jacobian > 0.25, got {jac_scaled}"

    print(
        "ALL TESTS PASSED: Causal masking & d_k=1024 Softmax saturation proof verified! "
        f"(jac_unscaled={jac_unscaled:.4e} vs jac_scaled={jac_scaled:.4f})"
    )


if __name__ == "__main__":
    run_tests()
