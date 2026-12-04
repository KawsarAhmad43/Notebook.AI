# 03.04 — Support Vector Machines: Primal Hinge & Dual Kernel SVM (From Scratch)

## 1. What You Will Learn & Real ML Problem
Suppose you have two classes arranged like a bullseye target: Class 0 is a small circle near `(0, 0)`, and Class 1 is a ring around it at radius `1.8`. No straight line can separate a ring from its center!

Meanwhile, even when classes *are* linearly separable, Logistic Regression is happy with *any* line that separates them. A **Support Vector Machine (SVM)** asks a sharper geometric question: *"Which line leaves the widest possible street (margin) between the two classes?"* And using the **Dual + Kernel Trick**, it bends that street around circles and moons without ever creating infinite feature columns.

---

## 2. Watch It Break (Minimal Example)
Look at what happens when you apply a linear classifier to concentric circles:

```python
# Inner circle (radius 0.5, label 0) vs Outer ring (radius 1.8, label 1)
# Any linear model computes: score = w1*x1 + w2*x2 + b
# Because both classes are centered at (0, 0), every straight line
# cuts through the middle and gets ~50% accuracy (coin flip!).
```

**Why it broke:** A linear boundary `w . x + b = 0` is a flat plane. To separate an inner circle from an outer ring, you need a curved boundary like `x1^2 + x2^2 < 1.0`.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Maximum-Margin Geometry & Soft-Margin Hinge Loss
Using labels `y_i in {-1, +1}`, the two street edges are:
- `w . x + b = +1` (positive edge)
- `w . x + b = -1` (negative edge)

The distance between those two edges is `2 / ||w||`.
So **maximizing the margin** `2 / ||w||` is identical to **minimizing `0.5 * ||w||^2`**!

```
  +   +   +   |   street   |   -   -   -
    +   + [+] |  margin =  | [-]   -
  +   +       |  2 / ||w|| |       -   -
              ^            ^
        Support Vectors sit on or inside the street!
```

Real data has noise, so we allow points inside the street using **Hinge Loss**:
`hinge(i) = max(0, 1 - y_i * (w . x_i + b))`
- If `y_i * (w . x_i + b) >= 1`: point is safely outside the street -> `hinge = 0` (zero gradient!).
- If `y_i * (w . x_i + b) < 1`: point violates the margin -> `hinge > 0` (pushes `w` and `b`).

**Primal Objective:** `L = (lam / 2) ||w||^2 + (1 / N) sum_i max(0, 1 - y_i (w . x_i + b))`

---

### B. The Dual & Kernel Trick (No Infinite Columns!)
Instead of solving for `w` (size `d`), the **Lagrangian Dual** solves for one multiplier `alpha_i` per training point (`0 <= alpha_i <= C`):
`f(x) = sum_{i=1..N} alpha_i * y_i * K(x_i, x) + b`

Notice two remarkable facts:
1. **Sparsity of Support Vectors:** Every safe point far from the street gets **`alpha_i = 0`**! Only the few points touching or violating the margin have `alpha_i > 0`—they are the **Support Vectors**.
2. **The Kernel Trick:** `K(x_i, x)` only needs the *similarity* (dot product) between two points in a higher-dimensional space, without ever building those coordinates:
   - **Linear:** `K(x, z) = x . z`
   - **Polynomial:** `K(x, z) = (x . z + c)^d`
   - **RBF (Gaussian):** `K(x, z) = exp(-gamma * ||x - z||^2)`
     *(Equivalent to an infinite-dimensional feature space! `K = 1` when `x == z`, and drops toward `0` as points move apart.)*

Concrete RBF example: For `gamma = 1.0`, a test point near `(0.1, 0.1)` has high similarity (`~0.8`) to inner-circle Support Vectors and tiny similarity (`~0.04`) to outer-ring Support Vectors, cleanly separating the bullseye!

---

### C. Simplified SMO (Sequential Minimal Optimization)
Because the dual has the constraint `sum_i alpha_i * y_i = 0`, we cannot change a single `alpha_i` alone. **SMO** picks two multipliers `(alpha_i, alpha_j)` at a time, updates `alpha_j` along the line, clips it to `[L, H]` inside `[0, C]`, adjusts `alpha_i` to keep the sum zero, and updates `b`.

---

## 4. Code Walkthrough (`implementations/`)
1. [`implementations/svm_scratch.py`](implementations/svm_scratch.py):
   - `PrimalHingeSVM.fit` runs subgradient descent with decaying step size `lr / (1 + 0.01 * epoch)`. Only points with `margin < 1.0` add to the hinge gradient.
   - `DualKernelSVM.fit` precomputes the `N x N` Gram matrix `K[i][j]`, checks KKT margin violations, updates pairs `(alpha_i, alpha_j)` via SMO, and discards all points with `alpha_i <= 1e-6` so `predict` only evaluates Support Vectors.
2. [`implementations/production_svm.py`](implementations/production_svm.py):
   - Uses `StandardScaler()` before `LinearSVC` and `SVC(kernel="rbf", gamma="scale")`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Use Cases
- **Small-to-Medium High-Dimensional Data:** Bioinformatics (gene expression with 10k features and 200 patients), text classification, and anomaly boundaries (`OneClassSVM`).

### Interview Traps
1. **"Why does an RBF SVM crash or crawl on 500,000 rows?"** The Kernel Gram matrix is `N x N` (`O(N^2)` memory, `O(N^2)` to `O(N^3)` training time). Above ~50k rows, use `LinearSVC` (primal) or tree ensembles.
2. **"What happens if you skip `StandardScaler` before an RBF SVM?"** `||x - z||^2` is dominated by the largest-scale feature, making the RBF kernel blind to all other features.
3. **"What do `C` and `gamma` control?"** Large `C` = narrow street, fewer margin violations (risk of overfitting). Large `gamma` = tight, spiky islands around each Support Vector (risk of overfitting).

### Practice Plan
```bash
python 03_classical_ml_and_experimentation/04_svm_and_kernel_trick/implementations/svm_scratch.py
python 03_classical_ml_and_experimentation/04_svm_and_kernel_trick/exercises/verify_ex_01.py
```
