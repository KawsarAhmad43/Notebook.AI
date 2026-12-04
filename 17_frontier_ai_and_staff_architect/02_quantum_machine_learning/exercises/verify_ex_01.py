"""Verification suite for Exercise 17.02."""

import math
from ex_01_quantum_vqc import measure_z0, parameter_shift_single, ry_matrix


def main():
    m = ry_matrix(math.pi)
    assert abs(m[0][0].real) < 1e-9 and abs(m[1][0].real - 1.0) < 1e-9

    # |10> state -> q0=1 -> <Z_0> = -1.0
    assert abs(measure_z0([0j, 0j, 1 + 0j, 0j]) - (-1.0)) < 1e-9
    # Equal Bell state (|00> + |11>)/sqrt(2) -> <Z_0> = 0.0
    s = 1.0 / math.sqrt(2.0)
    assert abs(measure_z0([complex(s, 0), 0j, 0j, complex(s, 0)])) < 1e-9

    # f(theta) = cos(theta) -> df/dtheta = -sin(theta)
    grad = parameter_shift_single(math.cos, 0.7)
    assert abs(grad - (-math.sin(0.7))) < 1e-9

    print("ALL CHECKS PASSED for Exercise 17.02!")


if __name__ == "__main__":
    main()
