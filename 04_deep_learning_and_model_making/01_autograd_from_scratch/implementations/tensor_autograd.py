"""
Pure-Python 2D Mini-Tensor Autograd engine (zero external dependencies).
Demonstrates matrix multiplication backward rules and broadcast-sum reduction
when a (1, cols) bias is added to a (batch, cols) activation matrix.
"""

from __future__ import annotations
import math
import random
from typing import Callable, List, Set, Tuple


Matrix = List[List[float]]


def _zeros(rows: int, cols: int) -> Matrix:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def _shape(m: Matrix) -> Tuple[int, int]:
    return (len(m), len(m[0]) if m else 0)


class Tensor:
    """2D matrix node with reverse-mode autograd."""

    def __init__(
        self,
        data: Matrix,
        _children: Tuple["Tensor", ...] = (),
        _op: str = "",
    ) -> None:
        self.data: Matrix = [[float(v) for v in row] for row in data]
        self.shape: Tuple[int, int] = _shape(self.data)
        self.grad: Matrix = _zeros(*self.shape)
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set["Tensor"] = set(_children)
        self._op: str = _op

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op='{self._op}')"

    @staticmethod
    def randn(rows: int, cols: int, std: float = 1.0) -> "Tensor":
        return Tensor([[random.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)])

    @staticmethod
    def zeros(rows: int, cols: int) -> "Tensor":
        return Tensor(_zeros(rows, cols))

    def __add__(self, other: "Tensor") -> "Tensor":
        r1, c1 = self.shape
        r2, c2 = other.shape
        assert c1 == c2 and (r1 == r2 or r2 == 1 or r1 == 1), (
            f"Incompatible shapes for add: {self.shape} vs {other.shape}"
        )
        rows = max(r1, r2)
        out_data = [
            [self.data[i if r1 > 1 else 0][j] + other.data[i if r2 > 1 else 0][j] for j in range(c1)]
            for i in range(rows)
        ]
        out = Tensor(out_data, (self, other), "+")

        def _backward() -> None:
            # If a tensor was broadcast along rows (r == 1), sum gradients across batch rows
            for i in range(rows):
                si = i if r1 > 1 else 0
                oi = i if r2 > 1 else 0
                for j in range(c1):
                    g = out.grad[i][j]
                    self.grad[si][j] += g
                    other.grad[oi][j] += g

        out._backward = _backward
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        m, k1 = self.shape
        k2, n = other.shape
        assert k1 == k2, f"Matmul shape mismatch: {self.shape} @ {other.shape}"

        out_data = _zeros(m, n)
        for i in range(m):
            for k in range(k1):
                a_ik = self.data[i][k]
                for j in range(n):
                    out_data[i][j] += a_ik * other.data[k][j]

        out = Tensor(out_data, (self, other), "@")

        def _backward() -> None:
            # dL/dA = dL/dZ @ B^T  -> shape (m, n) @ (n, k) = (m, k)
            for i in range(m):
                for k in range(k1):
                    acc = 0.0
                    for j in range(n):
                        acc += out.grad[i][j] * other.data[k][j]
                    self.grad[i][k] += acc

            # dL/dB = A^T @ dL/dZ  -> shape (k, m) @ (m, n) = (k, n)
            for k in range(k1):
                for j in range(n):
                    acc = 0.0
                    for i in range(m):
                        acc += self.data[i][k] * out.grad[i][j]
                    other.grad[k][j] += acc

        out._backward = _backward
        return out

    def relu(self) -> "Tensor":
        r, c = self.shape
        out_data = [[max(0.0, self.data[i][j]) for j in range(c)] for i in range(r)]
        out = Tensor(out_data, (self,), "ReLU")

        def _backward() -> None:
            for i in range(r):
                for j in range(c):
                    if self.data[i][j] > 0.0:
                        self.grad[i][j] += out.grad[i][j]

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        r, c = self.shape
        out_data = [[math.tanh(self.data[i][j]) for j in range(c)] for i in range(r)]
        out = Tensor(out_data, (self,), "tanh")

        def _backward() -> None:
            for i in range(r):
                for j in range(c):
                    t = out.data[i][j]
                    self.grad[i][j] += (1.0 - t * t) * out.grad[i][j]

        out._backward = _backward
        return out

    def mse_loss(self, target: "Tensor") -> "Tensor":
        assert self.shape == target.shape, f"Shape mismatch: {self.shape} vs {target.shape}"
        r, c = self.shape
        n = r * c
        total = 0.0
        for i in range(r):
            for j in range(c):
                diff = self.data[i][j] - target.data[i][j]
                total += diff * diff
        out = Tensor([[total / n]], (self,), "MSE")

        def _backward() -> None:
            scale = (2.0 / n) * out.grad[0][0]
            for i in range(r):
                for j in range(c):
                    self.grad[i][j] += scale * (self.data[i][j] - target.data[i][j])

        out._backward = _backward
        return out

    def zero_grad(self) -> None:
        r, c = self.shape
        self.grad = _zeros(r, c)

    def backward(self) -> None:
        assert self.shape == (1, 1), "backward() must be called on a scalar (1, 1) Tensor"
        topo: List[Tensor] = []
        visited: Set[Tensor] = set()

        def build_topo(node: Tensor) -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)
        self.grad = [[1.0]]
        for node in reversed(topo):
            node._backward()


def demo() -> None:
    random.seed(7)
    # 2-layer MLP: (4, 2) -> (4, 8) -> (4, 1) on XOR
    x = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = Tensor([[0.0], [1.0], [1.0], [0.0]])

    w1 = Tensor.randn(2, 8, std=0.7)
    b1 = Tensor.zeros(1, 8)
    w2 = Tensor.randn(8, 1, std=0.5)
    b2 = Tensor.zeros(1, 1)
    params = [w1, b1, w2, b2]

    for step in range(150):
        h = ((x @ w1) + b1).tanh()
        pred = (h @ w2) + b2
        loss = pred.mse_loss(y)

        for p in params:
            p.zero_grad()
        loss.backward()

        lr = 0.2
        for p in params:
            r, c = p.shape
            for i in range(r):
                for j in range(c):
                    p.data[i][j] -= lr * p.grad[i][j]

        if step in (0, 75, 149):
            print(f"step={step:3d} | XOR MSE loss={loss.data[0][0]:.6f}")


if __name__ == "__main__":
    demo()
