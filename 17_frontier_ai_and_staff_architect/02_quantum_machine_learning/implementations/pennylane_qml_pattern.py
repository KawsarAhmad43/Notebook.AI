"""Production PennyLane QML Pattern (optional pennylane dependency)."""

from __future__ import annotations


def run_pennylane_demo():
    try:
        import pennylane as qml
        from pennylane import numpy as pnp
    except ImportError:
        print("pennylane not installed. Install with `pip install pennylane` to run hardware/QNode backend.")
        return

    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(x, weights):
        qml.AngleEmbedding(x, wires=[0, 1], rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=[0, 1])
        return qml.expval(qml.PauliZ(0))

    weights = pnp.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]], requires_grad=True)
    x = pnp.array([0.5, 1.2], requires_grad=False)
    print("PennyLane QNode <Z_0>:", float(circuit(x, weights)))


if __name__ == "__main__":
    run_pennylane_demo()
