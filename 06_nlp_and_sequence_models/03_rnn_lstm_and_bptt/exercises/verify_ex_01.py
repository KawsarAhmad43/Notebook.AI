"""Automated verification for Exercise 06.3.1 (BPTT & LSTM Highway)."""

import math
from ex_01_bptt_and_bottleneck import (
    clip_grad_norm,
    lstm_cell_step,
    rnn_step_backward,
)


def l2_norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def run_tests() -> None:
    # 1. Verify rnn_step_backward exact math
    W_hh = [[0.5, 0.0], [0.0, 0.5]]
    h_t = [0.0, 0.6]  # 1 - h_t^2 = [1.0, 0.64]
    grad_h_t = [2.0, 1.0]
    grad_prev = rnn_step_backward(grad_h_t, h_t, W_hh)
    assert abs(grad_prev[0] - 1.0) < 1e-6, f"Expected 1.0, got {grad_prev[0]}"
    assert abs(grad_prev[1] - 0.32) < 1e-6, f"Expected 0.32, got {grad_prev[1]}"

    # 2. Verify vanishing gradient over 30 steps with ||W_hh|| < 1
    g = [1.0, 1.0]
    for _ in range(30):
        g = rnn_step_backward(g, [0.5, 0.5], W_hh)
    assert l2_norm(g) < 1e-9, f"Expected vanishing gradient < 1e-9, got {l2_norm(g)}"

    # 3. Verify LSTM cell-state highway
    c = lstm_cell_step(c_prev=2.0, f_gate=0.9, i_gate=0.5, g_candidate=0.4)
    assert abs(c - 2.0) < 1e-6, f"Expected 2.0, got {c}"

    # 4. Verify clip_grad_norm
    clipped, orig = clip_grad_norm([3.0, 4.0], max_norm=2.5)
    assert abs(orig - 5.0) < 1e-6
    assert abs(l2_norm(clipped) - 2.5) < 1e-6

    unchanged, orig2 = clip_grad_norm([1.0, 1.0], max_norm=5.0)
    assert unchanged == [1.0, 1.0]
    assert abs(orig2 - math.sqrt(2.0)) < 1e-6

    print("ALL TESTS PASSED: BPTT Jacobian decay, LSTM cell highway & grad clipping verified!")


if __name__ == "__main__":
    run_tests()
