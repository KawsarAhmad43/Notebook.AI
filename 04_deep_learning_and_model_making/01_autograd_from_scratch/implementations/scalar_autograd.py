"""
From-scratch scalar Reverse-Mode Autograd engine (zero external dependencies).
Supports +, -, *, /, **, exp, log, tanh, relu, and .backward() via topological sort.
Includes minimal Neuron, Layer, and MLP classes built on top of Value.
"""

from __future__ import annotations
import math
import random
from typing import Callable, Iterable, List, Set, Tuple, Union


Number = Union[int, float]


class Value:
    """A scalar node in a dynamic computation graph."""

    def __init__(
        self,
        data: float,
        _children: Tuple["Value", ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data: float = float(data)
        self.grad: float = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set["Value"] = set(_children)
        self._op: str = _op
        self.label: str = label

    def __repr__(self) -> str:
        prefix = f"{self.label}=" if self.label else ""
        return f"Value({prefix}data={self.data:.4f}, grad={self.grad:.4f})"

    @staticmethod
    def _wrap(other: Union["Value", Number]) -> "Value":
        return other if isinstance(other, Value) else Value(other)

    def __add__(self, other: Union["Value", Number]) -> "Value":
        other = self._wrap(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            # Local derivative of (a + b) w.r.t. both inputs is 1.0
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: Union["Value", Number]) -> "Value":
        return self + other

    def __mul__(self, other: Union["Value", Number]) -> "Value":
        other = self._wrap(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            # Always use += so fan-out nodes accumulate gradients from every branch
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: Union["Value", Number]) -> "Value":
        return self * other

    def __neg__(self) -> "Value":
        return self * -1.0

    def __sub__(self, other: Union["Value", Number]) -> "Value":
        return self + (-self._wrap(other))

    def __rsub__(self, other: Union["Value", Number]) -> "Value":
        return self._wrap(other) + (-self)

    def __pow__(self, exponent: Number) -> "Value":
        assert isinstance(exponent, (int, float)), "Exponent must be int or float"
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            # d/dx (x^c) = c * x^(c - 1)
            if self.data == 0.0 and exponent < 1.0:
                local_grad = 0.0
            else:
                local_grad = exponent * (self.data ** (exponent - 1.0))
            self.grad += local_grad * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other: Union["Value", Number]) -> "Value":
        return self * (self._wrap(other) ** -1.0)

    def __rtruediv__(self, other: Union["Value", Number]) -> "Value":
        return self._wrap(other) * (self ** -1.0)

    def exp(self) -> "Value":
        val = math.exp(self.data)
        out = Value(val, (self,), "exp")

        def _backward() -> None:
            # d/dx (e^x) = e^x = out.data
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self, eps: float = 1e-12) -> "Value":
        clamped = max(self.data, eps)
        out = Value(math.log(clamped), (self,), "log")

        def _backward() -> None:
            # d/dx ln(x) = 1 / x
            self.grad += (1.0 / clamped) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> "Value":
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            # d/dx tanh(x) = 1 - tanh(x)^2
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Value":
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "ReLU")

        def _backward() -> None:
            self.grad += (1.0 if self.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        """Compute d(self)/d(node) for every ancestor node in the DAG."""
        topo: List[Value] = []
        visited: Set[Value] = set()

        def build_topo(node: Value) -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        # Seed gradient at the root output node
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


class Neuron:
    """Single neuron: y = act(w . x + b)."""

    def __init__(self, nin: int, nonlin: str = "tanh") -> None:
        scale = (2.0 / nin) ** 0.5 if nonlin == "relu" else (1.0 / nin) ** 0.5
        self.w = [Value(random.gauss(0.0, scale)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: Iterable[Union[Value, float]]) -> Value:
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.nonlin == "relu":
            return act.relu()
        if self.nonlin == "tanh":
            return act.tanh()
        return act

    def parameters(self) -> List[Value]:
        return self.w + [self.b]


class Layer:
    """Fully connected layer of Neurons."""

    def __init__(self, nin: int, nout: int, nonlin: str = "tanh") -> None:
        self.neurons = [Neuron(nin, nonlin=nonlin) for _ in range(nout)]

    def __call__(self, x: Iterable[Union[Value, float]]) -> Union[Value, List[Value]]:
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self) -> List[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    """Multi-Layer Perceptron built on scalar Value nodes."""

    def __init__(self, nin: int, nouts: List[int], hidden_nonlin: str = "tanh") -> None:
        sizes = [nin] + nouts
        self.layers = [
            Layer(
                sizes[i],
                sizes[i + 1],
                nonlin=hidden_nonlin if i < len(nouts) - 1 else "linear",
            )
            for i in range(len(nouts))
        ]

    def __call__(self, x: Iterable[Union[Value, float]]) -> Union[Value, List[Value]]:
        for layer in self.layers:
            x = layer(x)
        return x  # type: ignore[return-value]

    def parameters(self) -> List[Value]:
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0


def demo() -> None:
    # 1. Verify DAG fan-out and chain rule with exact numbers from notes.md
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")
    e = a * b
    d = e + c
    loss = d ** 2
    loss.backward()
    print(f"DAG check -> a.grad={a.grad:.1f} (expected -24.0), b.grad={b.grad:.1f} (expected 16.0)")

    # 2. Fan-out check: y = x * x + x at x = 3.0 -> dy/dx = 2*3 + 1 = 7.0
    x = Value(3.0, label="x")
    y = x * x + x
    y.backward()
    print(f"Fan-out check -> x.grad={x.grad:.1f} (expected 7.0)")

    # 3. Tiny MLP regression check
    random.seed(42)
    model = MLP(3, [4, 4, 1], hidden_nonlin="tanh")
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]

    for step in range(30):
        preds = [model(xi) for xi in xs]
        total_loss = sum(((yp - yt) ** 2 for yp, yt in zip(preds, ys)), Value(0.0))
        model.zero_grad()
        total_loss.backward()
        for p in model.parameters():
            p.data -= 0.05 * p.grad
        if step in (0, 14, 29):
            print(f"step={step:2d} | loss={total_loss.data:.6f}")


if __name__ == "__main__":
    demo()
