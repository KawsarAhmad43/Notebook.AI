"""
Automated verification tests for Exercise 04.5.1 (ex_01_amp_and_checkpointing.py).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_amp_and_checkpointing import (
    estimate_activation_vram_mb,
    needs_grad_scaler,
    simulate_bf16_truncation,
)


def test_grad_scaler_rule() -> None:
    assert needs_grad_scaler("fp16") is True
    assert needs_grad_scaler("bf16") is False
    assert needs_grad_scaler("fp32") is False
    print("[PASS] GradScaler rule (FP16 only)")


def test_bf16_truncation() -> None:
    small = 1e-6
    large = 70000.0
    bf_small = simulate_bf16_truncation(small)
    bf_large = simulate_bf16_truncation(large)
    assert 9e-7 < bf_small < 1.1e-6, f"BF16 should preserve 1e-6 without underflow, got {bf_small}"
    assert 69000.0 < bf_large < 71000.0, f"BF16 should preserve 70000 without overflow, got {bf_large}"
    print("[PASS] BF16 IEEE-754 truncation preserves FP32 dynamic range")


def test_vram_scaling() -> None:
    v_fp32 = estimate_activation_vram_mb(64, 200.0, use_checkpointing=False, dtype="fp32")
    v_bf16 = estimate_activation_vram_mb(64, 200.0, use_checkpointing=False, dtype="bf16")
    v_ckpt = estimate_activation_vram_mb(64, 200.0, use_checkpointing=True, dtype="bf16")
    print(f"[INFO] 64-layer VRAM -> FP32: {v_fp32:.0f} MB | BF16: {v_bf16:.0f} MB | BF16+Ckpt: {v_ckpt:.0f} MB")
    assert abs(v_fp32 - 12800.0) < 1e-6
    assert abs(v_bf16 - 6400.0) < 1e-6
    assert abs(v_ckpt - 1600.0) < 1e-6
    print("[PASS] O(L) -> O(sqrt(L)) VRAM reduction verified!")


if __name__ == "__main__":
    test_grad_scaler_rule()
    test_bf16_truncation()
    test_vram_scaling()
