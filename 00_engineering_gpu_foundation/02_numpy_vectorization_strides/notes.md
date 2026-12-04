# 00.02 — NumPy Memory Layout, Strides, Broadcasting & `einsum`

## 1. What You Will Learn & Real ML Problem
Suppose you are training a contrastive embedding model (like CLIP or a dense retriever) with a batch of **5,000 vectors**, each of dimension **512** (`float32`). You need the **5,000 × 5,000** matrix of pairwise squared Euclidean distances `||x_i - y_j||^2`.

If you write this with Python `for` loops, it takes **tens of seconds** per batch because CPython interprets bytecode on every single float. If you try to be clever and write 3D broadcasting (`x[:, None, :] - y[None, :, :]`), NumPy silently tries to allocate a `(5000, 5000, 512)` temporary tensor:

```text
5,000 × 5,000 × 512 × 4 bytes = 51,200,000,000 bytes ≈ 51.2 GB of RAM!
```

Your training job crashes immediately with an Out-Of-Memory (OOM) error—even though the final output matrix is only **100 MB** (`5000 × 5000 × 4` bytes).

Today you will learn how arrays actually sit in RAM, why `transpose()` and slicing cost **zero memory**, how broadcasting can blow up your RAM, and how algebraic identities + `einsum` give you **50x–500x speedups** without OOMing.

---

## 2. Watch It Break (Minimal Example)
Here are two classic silent bugs in NumPy/PyTorch codebases:

```python
import numpy as np

# Bug 1: Silent 51.2 GB temporary allocation via 3D broadcasting
x = np.random.randn(5000, 512).astype(np.float32)
y = np.random.randn(5000, 512).astype(np.float32)
dists = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)  # BOOM: OOM!

# Bug 2: Assuming transpose() copies data into row-major order
a = np.arange(12).reshape(3, 4)
b = a.T                 # Zero-copy view! Still shares a's buffer
b[0, 1] = 999           # Mutates `a[1, 0]` silently!
```

Bug 1 crashes production batch jobs. Bug 2 causes subtle data corruption when you mutate a slice or transpose thinking it is a fresh copy.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Row-Major (C) vs. Column-Major (F) Buffers & CPU Cache
Computer RAM is a **1D street of bytes**, not a 2D grid. When you create a `(3, 4)` matrix of numbers `0..11`, NumPy stores all 12 numbers in one flat 1D buffer:

```text
Flat 1D RAM buffer (C-order / Row-Major):
Index:  [ 0,  1,  2,  3 |  4,  5,  6,  7 |  8,  9, 10, 11 ]
          └── Row 0 ──┘   └── Row 1 ──┘   └── Row 2 ──┘
```

- **Row-major (`order="C"`, NumPy/PyTorch default):** Elements along the **last axis** sit next to each other in RAM.
- **Column-major (`order="F"`, Fortran/BLAS style):** Elements along the **first axis** sit next to each other (`[0, 4, 8, 1, 5, 9, ...]`).

Why does this matter for speed?
Modern CPUs do not fetch 1 float at a time from RAM. They pull a **64-byte cache line** (16 `float32` numbers at once) into ultra-fast L1/L2 cache.
- Summing across **rows** (`axis=1`) in C-order walks sequentially through RAM: **1 cache miss per 16 floats** + SIMD vector instructions (`AVX2`/`AVX-512`) add 8–16 floats in one CPU cycle.
- Summing down **columns** (`axis=0`) jumps by `stride[0]` bytes every step, thrashing the CPU cache.

### B. Stride Arithmetic: Why `transpose()` and Slicing Are O(1)
Instead of copying bytes when you transpose or slice, NumPy stores three tiny pieces of metadata on top of the 1D buffer:
1. `shape`: the size of each dimension, e.g. `(3, 4)`.
2. `strides`: how many elements (or bytes in NumPy) to jump in the 1D buffer to move by `+1` along each axis.
3. `offset`: the starting index in the 1D buffer.

The universal lookup formula for element `(i, j)` is:

```text
offset(i, j) = base_offset + i * stride[0] + j * stride[1]
```

Walk through a `(3, 4)` C-order array:
- Moving 1 column right (`j + 1`) moves **1 element** in RAM -> `stride[1] = 1`.
- Moving 1 row down (`i + 1`) skips all 4 columns of the current row -> `stride[0] = 4`.
- Element `(2, 3)` lives at `0 + 2 * 4 + 3 * 1 = 11`.

Now watch what happens when you call `a.T` (transpose):

```text
Original a: shape=(3, 4), strides=(4, 1)  ──►  C-contiguous = True
a.T view:   shape=(4, 3), strides=(1, 4)  ──►  C-contiguous = False (0 bytes copied!)
```

NumPy simply **swaps `shape` and `strides`** in O(1) time! The underlying 1D buffer is untouched. Calling `a[1:3]` (slicing rows 1 and 2) just sets `base_offset = 4` and `shape = (2, 4)`—also O(1) and zero-copy.

### C. Broadcasting Rules & Avoiding the 3D RAM Blowup
When operating on two arrays of different shapes, NumPy aligns their shapes **from right to left**:
1. If one array has fewer dimensions, pad its shape with `1`s on the **left**.
2. Two dimensions are compatible if they are **equal**, or **one of them is `1`** (which gets virtually stretched without copying—until an op materializes the output!).

Look at `(5000, 1, 512)` vs `(1, 5000, 512)`:
- Axis 2: `512 == 512` (match)
- Axis 1: `1` vs `5000` (stretches to `5000`)
- Axis 0: `5000` vs `1` (stretches to `5000`)
- Result of `x[:, None, :] - y[None, :, :]`: materializes a real `(5000, 5000, 512)` tensor (**51.2 GB**)!

**The Fix (Algebraic Expansion):**
Expand the squared norm formula:

```text
||x_i - y_j||^2 = ||x_i||^2 + ||y_j||^2 - 2 * (x_i · y_j)
```

Look at the shapes now:
- `x_sq = sum(x^2, axis=1, keepdims=True)` -> shape `(5000, 1)` (**20 KB**)
- `y_sq = sum(y^2, axis=1, keepdims=True).T` -> shape `(1, 5000)` (**20 KB**)
- `x @ y.T` -> BLAS matrix multiply, shape `(5000, 5000)` (**100 MB**)
- Total peak memory drops from **51.2 GB to ~100 MB** (**512x less RAM**), and matrix multiplication runs on highly tuned BLAS kernels!

### D. `einsum` Contraction Notation
`np.einsum("left_indices,right_indices->output_indices", A, B)` is a mini-language for tensor contractions:
- **Indices appearing in the output** are kept (free indices).
- **Indices missing from the output** are summed over (contracted).

| Operation | Equation | Input Shapes | Output Shape |
| :--- | :--- | :--- | :--- |
| Batch Matmul | `"bij,bjk->bik"` | `(B,I,J), (B,J,K)` | `(B,I,K)` |
| Matrix Trace | `"ii->"` | `(N,N)` | `()` scalar |
| Outer Product | `"i,j->ij"` | `(I,), (J,)` | `(I,J)` |
| Attention `QK^T` | `"bhqd,bhkd->bhqk"` | `(B,H,Q,D), (B,H,K,D)` | `(B,H,Q,K)` |

---

## 4. Code Walkthrough (`implementations/`)
1. **`implementations/strided_array_sim.py` (From-Scratch, Zero Dependencies):**
   - `compute_c_strides(shape)` and `compute_f_strides(shape)` compute row-major vs column-major strides.
   - `StridedArray` stores a flat `list[float]`, `shape`, `strides`, and `offset`.
   - `transpose()` and `slice_dim0()` return new `StridedArray` views pointing to the **exact same `buffer`** in O(1) time.
   - `broadcast_shapes(a, b)` implements NumPy's right-to-left dimension alignment and raises `ValueError` on mismatch.
   - `pairwise_l2_algebraic(x, y)` computes `||x||^2 + ||y||^2 - 2 x y^T` and clamps tiny negative floating-point noise to `0.0`.
2. **`implementations/numpy_vectorized_ops.py` (Production NumPy):**
   - Benchmarks Python nested loops vs 3D broadcasting vs algebraic expansion.
   - Implements `cosine_similarity_matrix`, numerically stable `stable_softmax` (subtracting `max` before `exp`), and `einsum_examples()` covering all 4 contractions.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
1. **Floating-point cancellation in `||x||^2 + ||y||^2 - 2 x^T y`:** When `x_i == y_j` and magnitudes are large (e.g. `1e6`), floating-point rounding can produce `-1e-4` instead of `0.0`. Taking `sqrt` of that gives `NaN`! **Always clamp `np.maximum(sq_dists, 0.0)` before `np.sqrt`.**
2. **`einsum` vs `@` (`matmul`):** `np.einsum` is awesome for readability on 4D attention tensors (`"bhqd,bhkd->bhqk"`), and `optimize=True` picks good contraction orders for 3+ tensors. For plain 2D/3D matmul, `@` dispatches directly to BLAS with lower Python overhead.
3. **Mutating a view:** Slicing and transposing return views. If you need an independent buffer, call `.copy()` explicitly.

### Run & Practice Commands
```powershell
# 1. Run the from-scratch strided simulator
python 00_engineering_gpu_foundation/02_numpy_vectorization_strides/implementations/strided_array_sim.py

# 2. Run the production NumPy benchmark (requires numpy)
python 00_engineering_gpu_foundation/02_numpy_vectorization_strides/implementations/numpy_vectorized_ops.py

# 3. Complete exercises/ex_01_strides_and_einsum.py, then verify:
python 00_engineering_gpu_foundation/02_numpy_vectorization_strides/exercises/verify_ex_01.py
```
