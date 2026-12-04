"""Verification script for Exercise 16.3.1 (Timed 45-Minute Coding Drills)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_timed_drills as ex


def run_tests() -> None:
    # 1. Stable sigmoid (must not overflow on extreme negative/positive inputs)
    assert abs(ex.stable_sigmoid(0.0) - 0.5) < 1e-9
    assert ex.stable_sigmoid(-1000.0) == 0.0
    assert ex.stable_sigmoid(1000.0) == 1.0

    # 2. LoRA forward (zero-init B preserves W_0; non-zero B adds scaled delta)
    w0 = [[1.0, 0.0], [0.0, 1.0]]
    a = [[0.5, 0.5]]
    b_zero = [[0.0], [0.0]]
    assert ex.lora_forward([2.0, 4.0], w0, a, b_zero, alpha=2.0) == [2.0, 4.0]

    b_nonzero = [[1.0], [-1.0]]
    # ax = [0.5*2 + 0.5*4] = [3.0]; scale = 2.0/1 = 2.0; delta = [6.0, -6.0]
    out = ex.lora_forward([2.0, 4.0], w0, a, b_nonzero, alpha=2.0)
    assert abs(out[0] - 8.0) < 1e-6 and abs(out[1] - (-2.0)) < 1e-6

    # 3. IoU
    iou_same = ex.compute_iou([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0])
    assert abs(iou_same - 1.0) < 1e-6
    iou_disjoint = ex.compute_iou([0.0, 0.0, 5.0, 5.0], [10.0, 10.0, 15.0, 15.0])
    assert abs(iou_disjoint - 0.0) < 1e-6

    # 4. RRF
    fused = ex.reciprocal_rank_fusion([["d1", "d2", "d3"], ["d2", "d1", "d4"]], k=60)
    # d1: 1/61 + 1/62; d2: 1/62 + 1/61 -> tie broken alphabetically by doc_id ("d1" < "d2")
    assert fused[0][0] == "d1" and fused[1][0] == "d2"
    assert abs(fused[0][1] - (1.0 / 61 + 1.0 / 62)) < 1e-9

    print("ALL 16.03 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
