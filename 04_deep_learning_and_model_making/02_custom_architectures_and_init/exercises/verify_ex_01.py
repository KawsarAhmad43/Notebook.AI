"""
Automated verification tests for Exercise 04.2.1 (ex_01_init_variance.py).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_init_variance import (
    kaiming_std,
    measure_30_layer_second_moment,
    residual_branch_scale,
    xavier_std,
)


def test_formulas() -> None:
    assert abs(kaiming_std(128) - math.sqrt(2.0 / 128)) < 1e-9
    assert abs(xavier_std(128, 128) - math.sqrt(1.0 / 128)) < 1e-9
    assert abs(residual_branch_scale(32) - (1.0 / math.sqrt(64.0))) < 1e-9
    print("[PASS] Init & residual scaling formulas")


def test_30_layer_variance() -> None:
    m_bad = measure_30_layer_second_moment(init_std=1.0, width=64, num_layers=30, seed=42)
    m_xavier = measure_30_layer_second_moment(
        init_std=xavier_std(64, 64), width=64, num_layers=30, seed=42
    )
    m_kaiming = measure_30_layer_second_moment(
        init_std=kaiming_std(64), width=64, num_layers=30, seed=42
    )
    print(f"[INFO] 30-layer 2nd moment -> N(0,1): {m_bad:.3e} | Xavier: {m_xavier:.3e} | Kaiming: {m_kaiming:.4f}")
    assert math.isinf(m_bad) or m_bad > 1e20, "N(0, 1) must explode over 30 layers"
    assert m_xavier < 1e-6, "Xavier on ReLU must collapse over 30 layers"
    assert 0.1 <= m_kaiming <= 10.0, f"Kaiming should preserve O(1) signal, got {m_kaiming}"
    print("[PASS] 30-layer signal preservation verified!")


if __name__ == "__main__":
    test_formulas()
    test_30_layer_variance()
