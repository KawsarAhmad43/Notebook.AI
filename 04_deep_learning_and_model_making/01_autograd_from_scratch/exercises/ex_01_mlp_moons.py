"""
Exercise 04.1.1 — Train a 2-Layer MLP on make_moons (Zero PyTorch / Zero NumPy)

Your task:
1. Complete the 4 TODOs in `StudentValue` (`__mul__`, `tanh`, `relu`, and `backward`).
2. Complete `train_moons_mlp` to train a 2 -> 8 -> 1 MLP with hinge or BCE loss
   until accuracy on the 2-moons dataset reaches >= 85%.

Run verification with:
    python 04_deep_learning_and_model_making/01_autograd_from_scratch/exercises/verify_ex_01.py
"""

from __future__ import annotations
import math
import random
from typing import Callable, List, Set, Tuple, Union


Number = Union[int, float]


class StudentValue:
    """Scalar autograd node for Exercise 04.1.1."""

    def __init__(
        self,
        data: float,
        _children: Tuple["StudentValue", ...] = (),
        _op: str = "",
    ) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set["StudentValue"] = set(_children)
        self._op = _op

    @staticmethod
    def _wrap(other: Union["StudentValue", Number]) -> "StudentValue":
        return other if isinstance(other, StudentValue) else StudentValue(other)

    def __add__(self, other: Union["StudentValue", Number]) -> "StudentValue":
        other = self._wrap(other)
        out = StudentValue(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: Union["StudentValue", Number]) -> "StudentValue":
        return self + other

    def __mul__(self, other: Union["StudentValue", Number]) -> "StudentValue":
        other = self._wrap(other)
        out = StudentValue(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            # TODO 1: Accumulate gradients into self.grad and other.grad.
            # Hint: Remember += (not =) so fan-out nodes (like x * x) sum both branches!
            raise NotImplementedError("Complete TODO 1 in __mul__._backward")

        out._backward = _backward
        return out

    def __rmul__(self, other: Union["StudentValue", Number]) -> "StudentValue":
        return self * other

    def __neg__(self) -> "StudentValue":
        return self * -1.0

    def __sub__(self, other: Union["StudentValue", Number]) -> "StudentValue":
        return self + (-self._wrap(other))

    def __pow__(self, exponent: Number) -> "StudentValue":
        out = StudentValue(self.data ** exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            self.grad += (exponent * (self.data ** (exponent - 1.0))) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> "StudentValue":
        t = math.tanh(self.data)
        out = StudentValue(t, (self,), "tanh")

        def _backward() -> None:
            # TODO 2: Implement local derivative of tanh(x): (1 - t^2) * out.grad
            raise NotImplementedError("Complete TODO 2 in tanh._backward")

        out._backward = _backward
        return out

    def relu(self) -> "StudentValue":
        out = StudentValue(self.data if self.data > 0.0 else 0.0, (self,), "ReLU")

        def _backward() -> None:
            # TODO 3: Implement local derivative of ReLU: 1 if self.data > 0 else 0
            raise NotImplementedError("Complete TODO 3 in relu._backward")

        out._backward = _backward
        return out

    def backward(self) -> None:
        # TODO 4: Build topological order via post-order DFS, set self.grad = 1.0,
        # and call node._backward() in reverse topological order.
        raise NotImplementedError("Complete TODO 4 in backward()")


def make_moons_pure_python(
    n_samples: int = 80, noise: float = 0.08, seed: int = 42
) -> Tuple[List[List[float]], List[int]]:
    """Generate two interleaving half-circles with labels in {-1, +1}."""
    rng = random.Random(seed)
    n_outer = n_samples // 2
    n_inner = n_samples - n_outer
    xs: List[List[float]] = []
    ys: List[int] = []

    for i in range(n_outer):
        angle = math.pi * i / max(n_outer - 1, 1)
        x0 = math.cos(angle) + rng.gauss(0.0, noise)
        x1 = math.sin(angle) + rng.gauss(0.0, noise)
        xs.append([x0, x1])
        ys.append(1)

    for i in range(n_inner):
        angle = math.pi * i / max(n_inner - 1, 1)
        x0 = 1.0 - math.cos(angle) + rng.gauss(0.0, noise)
        x1 = 1.0 - math.sin(angle) - 0.5 + rng.gauss(0.0, noise)
        xs.append([x0, x1])
        ys.append(-1)

    return xs, ys


def train_moons_mlp(epochs: int = 60, lr: float = 0.08) -> Tuple[float, float]:
    """
    Build and train a 2 -> 8 -> 1 MLP on make_moons using StudentValue.
    Returns (final_loss, final_accuracy).
    """
    random.seed(1337)
    xs, ys = make_moons_pure_python(n_samples=80, noise=0.08, seed=42)

    # 2 -> 8 (tanh) -> 1 (linear)
    w1 = [[StudentValue(random.gauss(0.0, 0.7)) for _ in range(2)] for _ in range(8)]
    b1 = [StudentValue(0.0) for _ in range(8)]
    w2 = [StudentValue(random.gauss(0.0, 0.4)) for _ in range(8)]
    b2 = StudentValue(0.0)
    params = [w for row in w1 for w in row] + b1 + w2 + [b2]

    def forward(x: List[float]) -> StudentValue:
        h = []
        for j in range(8):
            act = w1[j][0] * x[0] + w1[j][1] * x[1] + b1[j]
            h.append(act.tanh())
        out = b2
        for j in range(8):
            out = out + w2[j] * h[j]
        return out

    final_loss = 0.0
    final_acc = 0.0

    for epoch in range(epochs):
        # TODO 5: Compute average SVM hinge loss: mean_i max(0, 1 - y_i * score_i)
        # Hint: (1 + (-y * score)).relu() gives max(0, 1 - y * score)
        # Then zero_grad all params, call loss.backward(), and update p.data -= lr * p.grad.
        raise NotImplementedError("Complete TODO 5 in train_moons_mlp")

    return final_loss, final_acc
