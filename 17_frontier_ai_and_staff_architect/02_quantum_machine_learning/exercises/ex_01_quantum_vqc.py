"""Exercise 17.02 — Quantum Statevector, Bell State & Parameter-Shift Gradient.

Complete the three functions below, then run:
  python 17_frontier_ai_and_staff_architect/02_quantum_machine_learning/exercises/verify_ex_01.py
"""

from __future__ import annotations

import math
from typing import Callable


def ry_matrix(theta: float) -> list[list[complex]]:
    """Return 2x2 RY(theta) unitary matrix:
    [[cos(t/2), -sin(t/2)],
     [sin(t/2),  cos(t/2)]]
    """
    raise NotImplementedError("Implement ry_matrix")


def measure_z0(state: list[complex]) -> float:
    """Return <Z_0> = (|state[0]|^2 + |state[1]|^2) - (|state[2]|^2 + |state[3]|^2)."""
    raise NotImplementedError("Implement measure_z0")


def parameter_shift_single(fn: Callable[[float], float], theta: float) -> float:
    """Compute exact derivative df/dtheta using the pi/2 Parameter-Shift Rule."""
    raise NotImplementedError("Implement parameter_shift_single")
