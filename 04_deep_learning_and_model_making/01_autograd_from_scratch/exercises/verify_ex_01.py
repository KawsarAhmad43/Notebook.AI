"""
Automated verification tests for Exercise 04.1.1 (ex_01_mlp_moons.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_mlp_moons import StudentValue, train_moons_mlp


def test_fanout_and_ops() -> None:
    # Test 1: Fan-out multiplication and addition
    x = StudentValue(3.0)
    y = x * x + x
    y.backward()
    assert abs(y.data - 12.0) < 1e-6, f"Expected y=12.0, got {y.data}"
    assert abs(x.grad - 7.0) < 1e-6, f"Expected x.grad=7.0, got {x.grad} (check += in __mul__)"

    # Test 2: tanh + relu chain
    a = StudentValue(0.5)
    b = (a * 2.0).tanh().relu()
    b.backward()
    expected_grad = 2.0 * (1.0 - (b.data ** 2))
    assert abs(a.grad - expected_grad) < 1e-6, f"Expected {expected_grad:.5f}, got {a.grad:.5f}"

    # Test 3: Negative relu blocks gradient
    c = StudentValue(-2.0)
    d = c.relu()
    d.backward()
    assert abs(c.grad - 0.0) < 1e-6, f"Expected 0.0 for negative ReLU, got {c.grad}"
    print("[PASS] StudentValue ops & fan-out gradients")


def test_moons_training() -> None:
    loss, acc = train_moons_mlp(epochs=60, lr=0.08)
    print(f"[INFO] Final moons loss={loss:.4f}, accuracy={acc * 100:.1f}%")
    assert acc >= 0.85, f"Expected accuracy >= 85%, got {acc * 100:.1f}%"
    print("[PASS] 2-layer MLP trained on make_moons with from-scratch Autograd!")


if __name__ == "__main__":
    test_fanout_and_ops()
    test_moons_training()
