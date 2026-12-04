# 01.03 — Jacobians, Hessians, Conditioning & SVD

## 1. What You Will Learn & Real ML Problem
Deep networks transform vectors through long chains of Jacobians, and weight matrices live on low-rank subspaces. Singular values govern:
- Whether gradients explode or vanish.
- Why **LoRA** can fine-tune a 70B LLM using `< 1%` of the parameters.
- Why ill-conditioned regression layers blow up on tiny floating-point noise.

**Real ML Problem:** Suppose you try to solve a linear layer `A x = b` where two input features are nearly collinear (`kappa(A) = 40,000`), or you try to compute the full Jacobian of a 1B-parameter network during backprop. Naive inversion amplifies `0.001` label noise into a `10.0` weight swing, and a full Jacobian would require exabytes of VRAM.

---

## 2. Watch It Break (Minimal Example)
```python
# Ill-conditioned 2x2 system: columns are nearly identical (kappa ~ 40,000)
A = [[1.0, 1.0],
     [1.0, 1.0001]]
b_clean = [2.0, 2.0001]  # true solution: x = [1.0, 1.0]
b_noisy = [2.0, 2.0011]  # tiny +0.001 measurement noise

det = A[0][0]*A[1][1] - A[0][1]*A[1][0]  # 0.0001!
x_noisy = [
    (A[1][1]*b_noisy[0] - A[0][1]*b_noisy[1]) / det,
    (-A[1][0]*b_noisy[0] + A[0][0]*b_noisy[1]) / det,
]
# x_noisy = [-9.0, 11.0] !! A 0.05% change in b caused a 1000% swing in x!
```
**Why it broke:** Dividing by `det = 0.0001` (equivalently, dividing by a tiny singular value `sigma_min`) multiplies measurement noise by `1 / sigma_min`.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Jacobians, VJP & JVP
For a function `f: R^n -> R^m`, the **Jacobian** `J` has shape `[m, n]` where `J[i, j] = df_i / dx_j`.
- **Reverse-Mode Autodiff (VJP):** Given an upstream gradient `v` of shape `[m]` (for a scalar loss `L`, `m = 1`), backprop computes `v^T J` (shape `[n]`) **directly** without ever allocating the `[m, n]` matrix `J`.
- **Forward-Mode Autodiff (JVP):** Given a tangent `u` of shape `[n]`, computes `J u` (shape `[m]`). Wins when `n << m` (few inputs, many outputs); VJP wins when `m << n` (1 scalar loss, millions of parameters).

### B. Hessians & Condition Number `kappa`
The **Hessian** `H` (`[n, n]`) is the matrix of second derivatives `d^2 L / (dx_i dx_j)`. Its eigenvalues `lambda_i` measure curvature along each principal axis.
- **Condition Number:** `kappa(A) = sigma_max / sigma_min`.
- Geometrically, `kappa = 1` is a perfect sphere (gradient points straight at the minimum). `kappa = 10,000` is a razor-thin canyon (gradient bounces violently across the narrow walls and crawls along the floor).

```
  kappa ~ 1 (well-conditioned)       kappa >> 1 (ill-conditioned ravine)
         . - .                       _____________________________________
       /   *   \                    (_____*_______________________________)
       \       /                     GD zig-zags vertically, barely moves!
         ' - '
```

### C. SVD (`A = U Sigma V^T`), Eckart-Young & LoRA
Any `[m, n]` matrix `A` factors into:
```
  A       =    U     @   Sigma   @    V^T
[m, n]       [m, m]     [m, n]       [n, n]
```
where `U` and `V` have orthonormal columns (rotations) and `Sigma` is diagonal with singular values `sigma_1 >= sigma_2 >= ... >= 0` (stretches).
- **Eckart-Young Theorem:** Keeping only the top `k` singular triplets gives `A_k = sum_{i=1}^k sigma_i u_i v_i^T`, which is provably the **best possible rank-k approximation** in Frobenius and spectral norm.
- **LoRA Connection:** Weight updates `Delta W` during LLM fine-tuning have fast-decaying singular values, so LoRA parameterizes `Delta W = B A` (`[d, r] @ [r, d]`) directly in rank `r`.
- **Pseudoinverse:** `A^+ = V Sigma^+ U^T`, where tiny singular values (`sigma_i < rcond * sigma_max`) are zeroed out instead of inverted—preventing the noise explosion shown in Section 2.

---

## 4. Code Walkthrough (`implementations/svd_and_conditioning.py`)
1. `demo_vjp_vs_full_jacobian()`: Shows `v^T W` produces the exact `[n]` gradient without materializing a transpose/full Jacobian.
2. `top_singular_triplet()` & `truncated_svd()`: Runs power iteration on `A^T A` to extract `(u_1, sigma_1, v_1)`, then subtracts `sigma_1 u_1 v_1^T` (deflation) to find the next singular triplet.
3. `demo_low_rank_compression()`: Compresses a noisy rank-2 `[12, 10]` matrix and shows `k = 2` captures `> 98%` of the signal with only `44/120` parameters.
4. `svd_pseudoinverse_solve()`: Drops singular values below `rcond * sigma_max` and recovers a stable minimum-norm solution `[1.000, 1.000]` even on the noisy ill-conditioned system.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan
- **Interview Trap (Full Jacobian):** Never call `torch.autograd.functional.jacobian` on a high-dimensional model when you only need a scalar loss gradient or Hessian-vector product—use `VJP` (`loss.backward()`) or `HVP`.
- **Numerical Stability Trap:** Solving normal equations `X^T X w = X^T y` **squares** the condition number: `kappa(X^T X) = kappa(X)^2`. Production solvers (`np.linalg.lstsq`, `scipy.linalg.lstsq`) use **SVD or QR** directly on `X` to avoid squaring `kappa`.

**Run & Verify:**
```bash
python 01_applied_math_and_statistical_ml/03_matrix_calculus_and_svd/implementations/svd_and_conditioning.py
python 01_applied_math_and_statistical_ml/03_matrix_calculus_and_svd/exercises/verify_ex_01.py
```
