"""
Verification Suite for Exercise 10.2.1: LoRALinear & Merge Parity
Run: python exercises/verify_ex_01.py
"""

from __future__ import annotations

import copy
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exercises.ex_01_lora_linear import StudentLoRALinear  # noqa: E402
from implementations.lora_from_scratch import matmul, transpose  # noqa: E402


def test_init_and_param_counts() -> None:
    layer = StudentLoRALinear(d_in=16, d_out=8, rank=2, alpha=4.0)
    assert len(layer.A) == 2 and len(layer.A[0]) == 16, "A must have shape [r, d_in]"
    assert len(layer.B) == 8 and len(layer.B[0]) == 2, "B must have shape [d_out, r]"
    assert all(val == 0.0 for row in layer.B for val in row), "B must be initialized to 0.0"

    x = [[0.3] * 16]
    out_lora = layer.forward(x)
    out_base = matmul(x, transpose(layer.W0))
    diff = max(abs(a - b) for r1, r2 in zip(out_lora, out_base) for a, b in zip(r1, r2))
    assert diff < 1e-12, "At step 0 (B=0), LoRA output must equal base W0 output"
    print("[PASS] test_init_and_param_counts")


def test_training_and_merge_parity() -> None:
    layer = StudentLoRALinear(d_in=12, d_out=6, rank=3, alpha=6.0, seed=9)
    w0_snapshot = copy.deepcopy(layer.W0)

    x = [[0.4, -0.2] * 6, [-0.5, 0.6] * 6]
    target = [[1.0] * 6, [-1.0] * 6]

    def mse(pred):
        return sum((pred[i][j] - target[i][j]) ** 2 for i in range(2) for j in range(6)) / 12.0

    initial_loss = mse(layer.forward(x))
    for _ in range(50):
        pred = layer.forward(x)
        grad_out = [
            [2.0 * (pred[i][j] - target[i][j]) / 12.0 for j in range(6)]
            for i in range(2)
        ]
        layer.sgd_step(x, grad_out, lr=0.25)

    final_loss = mse(layer.forward(x))
    assert final_loss < initial_loss * 0.2, f"LoRA failed to learn: {initial_loss:.4f} -> {final_loss:.4f}"
    assert layer.W0 == w0_snapshot, "W0 must stay frozen during LoRA training!"

    pre_merge = layer.forward(x)
    layer.merge()
    assert layer.merged is True, "merge() must set self.merged = True"
    post_merge = layer.forward(x)

    max_diff = max(abs(pre_merge[i][j] - post_merge[i][j]) for i in range(2) for j in range(6))
    assert max_diff < 1e-6, f"Post-merge parity failed: max_diff={max_diff:.2e}"
    print(f"[PASS] test_training_and_merge_parity (loss {initial_loss:.3f} -> {final_loss:.3f}, parity={max_diff:.2e})")


if __name__ == "__main__":
    test_init_and_param_counts()
    test_training_and_merge_parity()
    print("\nAll 10.02 verification checks passed!")
