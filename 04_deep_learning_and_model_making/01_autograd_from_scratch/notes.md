# 04.01 — Computation Graphs & Reverse-Mode Autograd Engine

## 1. What You Will Learn & Real ML Problem

Imagine you are training a small language model with 10 million parameters $\theta \in \mathbb{R}^{10^7}$ and a single scalar loss $L(\theta) \in \mathbb{R}$. To take one gradient descent step, you need the gradient vector $\nabla_\theta L$ — all 10 million partial derivatives $\frac{\partial L}{\partial \theta_1}, \dots, \frac{\partial L}{\partial \theta_{10^7}}$.

If you tried **numerical differentiation** (finite differences: $\frac{L(\theta + \epsilon e_i) - L(\theta)}{\epsilon}$), you would need **10,000,001 forward passes** for a single optimizer step. If one forward pass takes 10 milliseconds, one training step would take **27.7 hours**. **Forward-mode automatic differentiation** has the exact same problem: it computes one column of the Jacobian per pass, so 10 million inputs still require 10 million passes.

**Reverse-mode automatic differentiation (Autograd)** flips the direction. Because a neural network loss has **many inputs** ($N = 10^7$ parameters) and **one output** ($M = 1$ scalar loss), a single forward pass records the operations into a dynamic Directed Acyclic Graph (DAG), and a single backward pass computes **all 10 million partial derivatives simultaneously** in roughly $2\times$ the cost of one forward pass.

Understanding how this engine works under the hood is what lets you debug `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`, write custom PyTorch `autograd.Function` kernels, and reason about activation memory (VRAM) during training.

---

## 2. Watch It Break (Minimal Example)

Here is the single most common bug when people write an autograd engine from scratch. Suppose `x = 3.0` is used **twice** in the same expression: $y = x \cdot x + x = x^2 + x$. By calculus, $\frac{dy}{dx} = 2x + 1 = 7.0$ at $x = 3.0$.

```python
class BrokenValue:
    def __init__(self, data, _children=()):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)

    def __mul__(self, other):
        out = BrokenValue(self.data * other.data, (self, other))
        def _backward():
            # BUG: '=' overwrites self.grad instead of '+='!
            self.grad = other.data * out.grad
            other.grad = self.data * out.grad
        out._backward = _backward
        return out

x = BrokenValue(3.0)
y = x * x  # x appears twice as a child!
y.grad = 1.0
y._backward()
print(x.grad)  # Prints 3.0 instead of 6.0!
```

**Why it broke:** In `x * x`, `self` and `other` point to the **exact same `BrokenValue` object** `x`.
1. First line sets `x.grad = 3.0 * 1.0 = 3.0`.
2. Second line **overwrites** `x.grad = 3.0 * 1.0 = 3.0`, erasing the contribution from the left branch.

Whenever a node in a computation graph fans out to multiple downstream consumers (residual skip connections, weight sharing, or simply `x * x`), the multivariable chain rule says you **must sum** the incoming gradients: `self.grad += ...`.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### Forward vs. Reverse-Mode Complexity
Consider a function $f: \mathbb{R}^N \to \mathbb{R}^M$ with Jacobian $J \in \mathbb{R}^{M \times N}$:
- **Forward-mode** propagates tangent vectors $\dot{x} \in \mathbb{R}^N$ forward, computing one **Jacobian-Vector Product (JVP)** $J \dot{x}$ per pass. Cost to get full $J$: $O(N)$ passes.
- **Reverse-mode** propagates cotangent (sensitivity) vectors $\bar{y} = \frac{\partial L}{\partial y} \in \mathbb{R}^M$ backward, computing one **Vector-Jacobian Product (VJP)** $\bar{y}^T J$ per pass. Cost to get full $J$: $O(M)$ passes.

In deep learning, $N \approx 10^7\text{--}10^{11}$ and $M = 1$ (scalar loss). Reverse-mode wins by 7+ orders of magnitude.

### Concrete Numbers Walkthrough & Dynamic DAG
Let's trace a concrete expression with numbers:
$$a = 2.0, \quad b = -3.0, \quad c = 10.0$$
$$e = a \cdot b = -6.0, \quad d = e + c = 4.0, \quad L = d^2 = 16.0$$

During the **forward pass**, every operation creates a new node storing:
1. `data`: the computed numerical value.
2. `_prev`: pointers to its input parent nodes.
3. `_backward`: a tiny closure knowing the local derivative rule for that one operation.

```text
FORWARD PASS (values flow left -> right, caching activations):
  a (2.0) ──┐
            ├─[*]─> e (-6.0) ──┐
  b (-3.0) ─┘                  ├─[+]─> d (4.0) ──[**2]─> L (16.0)
                    c (10.0) ──┘

BACKWARD PASS (gradients flow right -> left, seeded with dL/dL = 1.0):
  a.grad = -24.0 <──┐
                    ├─[* local: b=-3, a=2] <── e.grad = 8.0 <──┐
  b.grad =  16.0 <──┘                                          ├─[+ local: 1, 1] <── d.grad = 8.0 <──[**2 local: 2*d=8] <── L.grad = 1.0
                                               c.grad = 8.0 <──┘
```

Check every number using the **multivariable chain rule**:
$$\frac{\partial L}{\partial x} = \sum_{y \in \text{consumers}(x)} \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}$$

1. Seed output: $\frac{\partial L}{\partial L} = 1.0$.
2. Across $L = d^2$: $\frac{\partial L}{\partial d} = 1.0 \cdot (2d) = 2(4.0) = 8.0$.
3. Across $d = e + c$: addition distributes gradients equally with local derivative $1$:
   - `e.grad += 1.0 * 8.0 = 8.0`
   - `c.grad += 1.0 * 8.0 = 8.0`
4. Across $e = a \cdot b$: multiplication swaps the other operand as the local derivative:
   - `a.grad += b.data * e.grad = (-3.0) * 8.0 = -24.0`
   - `b.grad += a.data * e.grad = (2.0) * 8.0 = 16.0`

### Why Topological Sort Is Mandatory
Suppose node `x` feeds both `u = x * 2` and `v = x + 1`, and `L = u + v`. If we called `u._backward()` and then immediately called `x._backward()` (if `x` had parents) **before** `v._backward()` ran, `x`'s parents would only receive half of `x`'s gradient!

To guarantee that every node's `.grad` is **completely accumulated** before it pushes gradients to its inputs, we:
1. Run a post-order depth-first search (DFS) from `L` to build a topological ordering `topo` (inputs first, `L` last).
2. Set `L.grad = 1.0`.
3. Iterate `for node in reversed(topo): node._backward()`.

### Core Local Derivative Rules (Scalar & Tensor)
| Operation | Forward | Local Backward Rule (`out.grad` $\to$ inputs) |
| :--- | :--- | :--- |
| Add | $z = x + y$ | $\bar{x} \mathrel{+}= \bar{z}$, $\bar{y} \mathrel{+}= \bar{z}$ |
| Multiply | $z = x \cdot y$ | $\bar{x} \mathrel{+}= y \cdot \bar{z}$, $\bar{y} \mathrel{+}= x \cdot \bar{z}$ |
| Power ($c$ const) | $z = x^c$ | $\bar{x} \mathrel{+}= c \cdot x^{c-1} \cdot \bar{z}$ |
| Exponential | $z = e^x$ | $\bar{x} \mathrel{+}= z \cdot \bar{z}$ |
| Natural Log | $z = \ln(x)$ | $\bar{x} \mathrel{+}= \frac{1}{x} \cdot \bar{z}$ |
| Tanh | $z = \tanh(x)$ | $\bar{x} \mathrel{+}= (1 - z^2) \cdot \bar{z}$ |
| ReLU | $z = \max(0, x)$ | $\bar{x} \mathrel{+}= \mathbf{1}[x > 0] \cdot \bar{z}$ |
| MatMul ($A \in \mathbb{R}^{m \times k}, B \in \mathbb{R}^{k \times n}$) | $Z = A B$ | $\bar{A} \mathrel{+}= \bar{Z} B^T$, $\bar{B} \mathrel{+}= A^T \bar{Z}$ |

Notice the shape check for MatMul:
- $Z$ has shape `(m, n)`, so $\bar{Z}$ also has shape `(m, n)`.
- $\bar{A}$ must have shape `(m, k)`: `(m, n) @ (n, k)` $\to$ `(m, k)`. That's $\bar{Z} B^T$.
- $\bar{B}$ must have shape `(k, n)`: `(k, m) @ (m, n)` $\to$ `(k, n)`. That's $A^T \bar{Z}$.

### Activation Memory Footprint: Training vs. Inference
Look at the backward rules above:
- Multiplication needs `x.data` and `y.data` saved from the forward pass.
- MatMul needs `A.data` and `B.data` saved from the forward pass.
- ReLU needs the boolean mask `x.data > 0` saved from the forward pass.

During **training**, PyTorch must keep all these intermediate activations alive in GPU VRAM until `.backward()` consumes them. During **inference** (`with torch.no_grad():`), no DAG is built and no intermediate activations are saved, cutting memory usage dramatically (often by 5x–10x).

---

## 4. Code Walkthrough

Inside `implementations/`, you have three files:

1. **`implementations/scalar_autograd.py`** (zero external dependencies):
   - Defines `Value`, a scalar node holding `.data`, `.grad`, `._prev`, and `._backward`.
   - Implements `+`, `*`, `-`, `/`, `**`, `exp()`, `log()`, `tanh()`, `relu()`, and `backward()`.
   - Includes `Neuron`, `Layer`, and `MLP` classes built purely on `Value`, plus a working demo.
   - **Key detail:** Every `_backward()` closure uses `+=` so fan-out nodes accumulate gradients properly.

2. **`implementations/tensor_autograd.py`** (pure Python 2D mini-Tensor, zero external dependencies):
   - Defines `Tensor` supporting 2D matrices `(rows, cols)` and row-vector broadcasting `(1, cols)` for biases.
   - Implements `matmul` (`@`), elementwise `+`, `*`, `relu()`, `tanh()`, `sum()`, and `mean()`.
   - **Key detail:** When a `(1, cols)` bias is broadcast-added to `(batch, cols)`, the backward pass sums `out.grad` along the batch axis (`axis=0`) so `bias.grad` keeps shape `(1, cols)`.

3. **`implementations/verify_with_pytorch.py`** (optional PyTorch cross-check):
   - Runs the exact same expression and MLP step through both our `Value` / `Tensor` engine and `torch.Tensor` (if PyTorch is installed) to confirm gradients match to $10^{-6}$.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Forgetting `+=` in `_backward`:** Overwrites gradients when a variable feeds two branches (`y = x * x`, residual connections, tied weights).
2. **Forgetting `optimizer.zero_grad()`:** Because autograd *accumulates* gradients (`+=`), failing to zero `.grad` between batches sums gradients across steps — useful only when intentionally doing gradient accumulation.
3. **In-place operations breaking saved tensors:** Modifying a tensor in-place (e.g., `x.relu_()` or `x += 1`) after it was saved for backward invalidates the cached forward activation. PyTorch tracks a `version_counter` and raises a `RuntimeError`.
4. **Detaching vs. `no_grad()`:** Calling `.detach()` creates a tensor sharing storage that stops gradient history at that point; `with torch.no_grad():` disables graph construction for an entire block.

### Practice Plan
Run the implementations and complete Exercise 04.1.1:
```bash
python 04_deep_learning_and_model_making/01_autograd_from_scratch/implementations/scalar_autograd.py
python 04_deep_learning_and_model_making/01_autograd_from_scratch/implementations/tensor_autograd.py
python 04_deep_learning_and_model_making/01_autograd_from_scratch/exercises/verify_ex_01.py
```
In `exercises/ex_01_mlp_moons.py`, you will implement the missing `backward` rules and training loop to classify a synthetic `make_moons` dataset using **only** your from-scratch `Value` autograd engine (zero PyTorch, zero NumPy).
