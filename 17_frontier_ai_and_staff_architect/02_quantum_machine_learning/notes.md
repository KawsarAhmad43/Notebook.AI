# 17.02 — Quantum Machine Learning: Statevectors, VQCs & Quantum Kernels

## 1. What You Will Learn & Real ML Problem
Classical computers represent `n` bits as one definite string (e.g., `01`). A quantum register of `n` **qubits** exists in a complex linear combination (superposition) of all `2^n` basis states simultaneously. **Quantum Machine Learning (QML)** encodes classical feature vectors into quantum states, applies trainable rotation gates (a **Variational Quantum Circuit**, or VQC), and measures expectation values to classify or compute **Quantum Kernels** in exponentially large Hilbert spaces.

> **Industry Reality Check:** Standard AI/ML engineering interviews at Google DeepMind, OpenAI, Meta, or startups rarely test QML. QML is a specialized frontier research area (Google Quantum AI, IBM Quantum, Xanadu/PennyLane) — useful to understand from first principles without confusing it with everyday production ML.

---

## 2. Watch It Break (Finite-Difference Gradient Noise)
On real quantum hardware (or shot-based simulators), measuring an expectation `<Z>` returns noisy estimates with variance ~ `1 / N_shots`.
```python
# BROKEN on quantum hardware: tiny finite difference eps = 1e-6
grad = (noisy_measure(theta + 1e-6) - noisy_measure(theta - 1e-6)) / (2e-6)
# Dividing shot noise (~0.01) by 2e-6 gives garbage gradients ~ 5,000!
```
**The Fix — Parameter-Shift Rule:** Because quantum rotation gates have eigenvalues `±1/2`, the **exact** derivative uses a macroscopic shift of `pi / 2`:
`df/dtheta = 0.5 * (f(theta + pi/2) - f(theta - pi/2))`
Zero step-size bias, and dividing by `2` instead of `2e-6` keeps shot noise bounded!

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Qubits & Tensor Products
- Single qubit: `|psi> = [alpha, beta]^T` where `alpha, beta` are complex numbers and `|alpha|^2 + |beta|^2 = 1`.
- Two qubits (`n=2`): `2^2 = 4` complex amplitudes `[c_00, c_01, c_10, c_11]^T`.
- **Hadamard Gate `H`:** Turns `|0>` into equal superposition `(|0> + |1>) / sqrt(2)`.
- **Rotation Gates `RX(theta)`, `RY(theta)`, `RZ(theta)`:** Rotate the qubit smoothly by angle `theta` (our trainable "weights").
- **CNOT Gate:** Flips target qubit if control qubit is `|1>`, creating **entanglement** (Bell state `(|00> + |11>) / sqrt(2)`).

### B. Variational Quantum Circuit (VQC) Pipeline
```text
x = [x0, x1]
   │
   ▼  Angle Encoding: RY(x0) on q0, RY(x1) on q1
[ |psi(x)> ]
   │
   ▼  Trainable Ansatz: RY(theta0), RY(theta1) + CNOT(0->1) + RY(theta2), RY(theta3)
[ |psi(x, theta)> ]
   │
   ▼  Measure <Z_0> = P(q0=0) - P(q0=1) in [-1, +1]
```

### C. Quantum Kernel Estimation
Instead of training a VQC, map `x -> |phi(x)>` and compute overlap similarity:
`K(x, z) = |<phi(x) | phi(z)>|^2`
Plug `K` directly into a classical **Dual Kernel SVM** (from Topic `03.04`)!

---

## 4. Code Walkthrough (`implementations/`)
- `quantum_ml_scratch.py`: Pure-Python `complex` statevector simulator (`H`, `RX`, `RY`, `RZ`, `CNOT`, `expectation_z0`), exact Parameter-Shift gradient verification, a 2-qubit VQC trained on non-linear XOR, and Quantum Kernel similarity.
- `pennylane_qml_pattern.py`: Standard PennyLane `qml.qnode` + `AngleEmbedding` + `StronglyEntanglingLayers` pattern.

---

## 5. Industry Trade-offs & Interview Traps
- **Barren Plateaus:** Deep random quantum circuits suffer exponentially vanishing gradients (`Var(grad) ~ 2^-n`), making random deep VQCs untrainable.
- **Practice:** Run `implementations/quantum_ml_scratch.py`, then complete `exercises/ex_01_quantum_vqc.py` and run `exercises/verify_ex_01.py`.
