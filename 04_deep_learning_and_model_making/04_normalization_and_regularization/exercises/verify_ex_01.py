"""
Automated verification tests for Exercise 04.4.1 (ex_01_broken_clinic.py).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_broken_clinic import (
    bug1_cross_entropy_from_logits,
    bug2_accumulate_grads_correctly,
    bug3_batchnorm_infer_single,
    bug4_clip_gradients,
    bug5_kaiming_init_std,
    student_layernorm,
    student_rmsnorm,
)


def test_norms() -> None:
    row = [1.0, 2.0, 3.0, 4.0]
    gamma = [1.0] * 4
    beta = [0.0] * 4
    ln = student_layernorm(row, gamma, beta)
    assert abs(sum(ln) / 4.0) < 1e-6, "LayerNorm output must have 0 mean when beta=0"
    assert abs(sum(v * v for v in ln) / 4.0 - 1.0) < 1e-4, "LayerNorm output must have ~1 variance"

    rms = student_rmsnorm(row, gamma)
    expected_rms = math.sqrt((1 + 4 + 9 + 16) / 4.0 + 1e-6)
    assert abs(rms[0] - 1.0 / expected_rms) < 1e-5
    assert abs(rms[3] - 4.0 / expected_rms) < 1e-5
    print("[PASS] LayerNorm & RMSNorm from scratch")


def test_5_clinic_fixes() -> None:
    # Bug 1: Cross-entropy on [2.0, 0.0, 0.0], target=0 -> -log(e^2 / (e^2 + 2)) = 0.24026...
    ce = bug1_cross_entropy_from_logits([2.0, 0.0, 0.0], 0)
    expected_ce = -math.log(math.exp(2.0) / (math.exp(2.0) + 2.0))
    assert abs(ce - expected_ce) < 1e-5, f"Bug 1 still broken: got {ce:.5f}, expected {expected_ce:.5f}"

    # Bug 2: zero_grad() before final step
    g = bug2_accumulate_grads_correctly([5.0, 3.0, 2.0])
    assert abs(g - 2.0) < 1e-6, f"Bug 2 still broken: expected 2.0, got {g}"

    # Bug 3: BatchNorm eval mode uses running stats
    bn_out = bug3_batchnorm_infer_single([3.0, 5.0], running_mean=[1.0, 1.0], running_var=[4.0, 4.0], eps=0.0)
    assert abs(bn_out[0] - 1.0) < 1e-4 and abs(bn_out[1] - 2.0) < 1e-4, f"Bug 3 still broken: {bn_out}"

    # Bug 4: Global L2 grad norm clipping
    clipped = bug4_clip_gradients([30.0, 40.0], max_norm=1.0)
    norm = math.sqrt(sum(v * v for v in clipped))
    assert abs(norm - 1.0) < 1e-6, f"Bug 4 still broken: clipped norm={norm}"

    # Bug 5: Kaiming std
    assert abs(bug5_kaiming_init_std(128) - math.sqrt(2.0 / 128)) < 1e-9, "Bug 5 still broken"
    print("[PASS] All 5 Broken Network Clinic bugs fixed!")


if __name__ == "__main__":
    test_norms()
    test_5_clinic_fixes()
