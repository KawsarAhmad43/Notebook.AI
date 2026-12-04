"""From-scratch 2-qubit Quantum Statevector Simulator, Parameter-Shift VQC, and Quantum Kernel.

Uses pure Python `complex` and `math` (zero external quantum libraries).
"""

from __future__ import annotations

import cmath
import math
from typing import Sequence

SQRT1_2 = 1.0 / math.sqrt(2.0)


def rx_gate(theta: float) -> list[list[complex]]:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return [[complex(c, 0), complex(0, -s)], [complex(0, -s), complex(c, 0)]]


def ry_gate(theta: float) -> list[list[complex]]:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return [[complex(c, 0), complex(-s, 0)], [complex(s, 0), complex(c, 0)]]


def h_gate() -> list[list[complex]]:
    return [[complex(SQRT1_2, 0), complex(SQRT1_2, 0)], [complex(SQRT1_2, 0), complex(-SQRT1_2, 0)]]


def apply_single_qubit_2q(state: list[complex], gate: list[list[complex]], target: int) -> list[complex]:
    """Apply a 2x2 unitary gate to qubit 0 (MSB) or qubit 1 (LSB) of a 4-dim statevector."""
    out = [0j] * 4
    bit = 1 if target == 0 else 0
    for i in range(4):
        if ((i >> bit) & 1) == 0:
            j = i | (1 << bit)
            a, b = state[i], state[j]
            out[i] = gate[0][0] * a + gate[0][1] * b
            out[j] = gate[1][0] * a + gate[1][1] * b
    return out


def apply_cnot_0_to_1(state: list[complex]) -> list[complex]:
    """CNOT with control=qubit 0, target=qubit 1: swaps |10> (idx 2) and |11> (idx 3)."""
    return [state[0], state[1], state[3], state[2]]


def expectation_z0(state: list[complex]) -> float:
    """Measure <Z_0> = P(q0=0) - P(q0=1) in [-1, +1]."""
    p0 = abs(state[0]) ** 2 + abs(state[1]) ** 2
    p1 = abs(state[2]) ** 2 + abs(state[3]) ** 2
    return p0 - p1


def vqc_forward(x: Sequence[float], params: Sequence[float]) -> float:
    """2-qubit VQC: Angle encoding -> parameterized RY layers + CNOT entanglement -> <Z_0>."""
    state = [1.0 + 0j, 0j, 0j, 0j]  # |00>
    # Feature encoding
    state = apply_single_qubit_2q(state, ry_gate(x[0]), 0)
    state = apply_single_qubit_2q(state, ry_gate(x[1]), 1)
    # Variational layer 1
    state = apply_single_qubit_2q(state, ry_gate(params[0]), 0)
    state = apply_single_qubit_2q(state, ry_gate(params[1]), 1)
    state = apply_cnot_0_to_1(state)
    # Variational layer 2
    state = apply_single_qubit_2q(state, ry_gate(params[2]), 0)
    state = apply_single_qubit_2q(state, ry_gate(params[3]), 1)
    state = apply_cnot_0_to_1(state)
    return expectation_z0(state)


def parameter_shift_grad(x: Sequence[float], params: list[float]) -> list[float]:
    """Exact quantum gradient via Parameter-Shift Rule: 0.5 * (f(t + pi/2) - f(t - pi/2))."""
    grads = []
    shift = math.pi / 2.0
    for k in range(len(params)):
        p_plus = list(params)
        p_minus = list(params)
        p_plus[k] += shift
        p_minus[k] -= shift
        grads.append(0.5 * (vqc_forward(x, p_plus) - vqc_forward(x, p_minus)))
    return grads


def quantum_feature_map(x: Sequence[float]) -> list[complex]:
    state = [1.0 + 0j, 0j, 0j, 0j]
    state = apply_single_qubit_2q(state, h_gate(), 0)
    state = apply_single_qubit_2q(state, h_gate(), 1)
    state = apply_single_qubit_2q(state, rx_gate(x[0]), 0)
    state = apply_single_qubit_2q(state, rx_gate(x[1]), 1)
    state = apply_cnot_0_to_1(state)
    return state


def quantum_kernel(x: Sequence[float], z: Sequence[float]) -> float:
    """K(x, z) = |<phi(x) | phi(z)>|^2."""
    sx = quantum_feature_map(x)
    sz = quantum_feature_map(z)
    inner = sum(a.conjugate() * b for a, b in zip(sx, sz))
    return abs(inner) ** 2


if __name__ == "__main__":
    # 1. Verify Bell state entanglement: H(q0) -> CNOT(0->1) gives (|00> + |11>)/sqrt(2)
    bell = apply_cnot_0_to_1(apply_single_qubit_2q([1 + 0j, 0j, 0j, 0j], h_gate(), 0))
    assert abs(abs(bell[0]) ** 2 - 0.5) < 1e-9 and abs(abs(bell[3]) ** 2 - 0.5) < 1e-9
    print("Bell state probs:", [round(abs(a) ** 2, 3) for a in bell])

    # 2. Verify Parameter-Shift matches tiny finite diff
    test_p = [0.4, -0.7, 1.1, 0.2]
    g_shift = parameter_shift_grad([1.0, 2.0], test_p)
    eps = 1e-6
    g_fd = []
    for k in range(4):
        p1, p2 = list(test_p), list(test_p)
        p1[k] += eps
        p2[k] -= eps
        g_fd.append((vqc_forward([1.0, 2.0], p1) - vqc_forward([1.0, 2.0], p2)) / (2 * eps))
    max_err = max(abs(a - b) for a, b in zip(g_shift, g_fd))
    assert max_err < 1e-7
    print(f"Parameter-Shift vs Finite-Diff max error: {max_err:.2e}")

    # 3. Train VQC on XOR-like quadrant problem (y in {-1, +1})
    data = [
        ([0.2, 0.2], 1.0),
        ([2.8, 2.8], 1.0),
        ([0.2, 2.8], -1.0),
        ([2.8, 0.2], -1.0),
    ]
    params = [0.3, -0.4, 0.5, -0.2]
    lr = 0.25
    for step in range(80):
        total_loss = 0.0
        acc_g = [0.0] * 4
        for x, y in data:
            pred = vqc_forward(x, params)
            err = pred - y
            total_loss += 0.5 * err * err
            g = parameter_shift_grad(x, params)
            for k in range(4):
                acc_g[k] += err * g[k] / len(data)
        for k in range(4):
            params[k] -= lr * acc_g[k]
    correct = sum(1 for x, y in data if (1.0 if vqc_forward(x, params) >= 0 else -1.0) == y)
    print(f"XOR VQC trained: accuracy={correct}/4, final loss={total_loss/4:.4f}")
    print("Quantum Kernel K(x,x):", round(quantum_kernel([1.0, 0.5], [1.0, 0.5]), 4))
