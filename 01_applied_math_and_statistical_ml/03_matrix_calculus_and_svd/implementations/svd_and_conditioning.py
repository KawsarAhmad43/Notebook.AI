"""
01.03 — Jacobians, Hessians, Conditioning & SVD (Pure Python)

Demonstrates:
1. Vector-Jacobian Product (VJP) vs explicit full Jacobian memory/compute.
2. Truncated SVD via power iteration + deflation: A_k = sum_{i=1}^k sigma_i u_i v_i^T.
3. Condition number kappa(A) = sigma_max / sigma_min and why ill-conditioned systems
   explode under naive inversion while truncated-SVD pseudoinverse stays stable.
"""

import math
import random


# ---------------------------------------------------------------------------
# 1. Pure-Python Matrix/Vector Primitives
# ---------------------------------------------------------------------------

def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm2(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: list[float]) -> list[float]:
    n = norm2(v)
    if n < 1e-15:
        return v[:]
    return [x / n for x in v]


def mat_transpose(A: list[list[float]]) -> list[list[float]]:
    m, n = len(A), len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_vec(A: list[list[float]], x: list[float]) -> list[float]:
    return [dot(row, x) for row in A]


def mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    m, k_dim = len(A), len(A[0])
    n = len(B[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for k in range(k_dim):
            aik = A[i][k]
            for j in range(n):
                out[i][j] += aik * B[k][j]
    return out


def frobenius_norm(A: list[list[float]]) -> float:
    return math.sqrt(sum(val * val for row in A for val in row))


# ---------------------------------------------------------------------------
# 2. VJP vs Explicit Full Jacobian
# ---------------------------------------------------------------------------

def demo_vjp_vs_full_jacobian() -> None:
    print("=" * 65)
    print("PART A: VJP (v^T J) vs Explicit Full Jacobian")
    print("=" * 65)
    # Consider linear layer y = W x, where W has shape [m=4, n=6]
    # For scalar loss L = sum_i v_i * y_i, dL/dx = v^T W (a VJP).
    rng = random.Random(7)
    m, n = 4, 6
    W = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(m)]
    v = [rng.gauss(0.0, 1.0) for _ in range(m)]  # upstream gradient dL/dy

    # Explicit Jacobian J = W has m*n = 24 entries; VJP computes v^T W directly in O(m*n)
    # without allocating an [m, n] intermediate in deeper graphs.
    vjp_direct = [sum(v[i] * W[i][j] for i in range(m)) for j in range(n)]

    # Check against explicit W^T @ v
    Wt = mat_transpose(W)
    vjp_explicit = mat_vec(Wt, v)
    max_diff = max(abs(a - b) for a, b in zip(vjp_direct, vjp_explicit))
    print(f"VJP shape: [{n}], max diff vs explicit J^T v: {max_diff:.2e}")
    print("In a 1B-param network, full Jacobian would be [1B, 1B] = 4 exabytes; VJP is [1B]!\n")


# ---------------------------------------------------------------------------
# 3. Truncated SVD via Power Iteration + Deflation
# ---------------------------------------------------------------------------

def top_singular_triplet(
    A: list[list[float]], n_iters: int = 200, seed: int = 0
) -> tuple[list[float], float, list[float]]:
    """Find top (u, sigma, v) of A using power iteration on A^T A."""
    m, n = len(A), len(A[0])
    At = mat_transpose(A)
    rng = random.Random(seed)
    v = normalize([rng.gauss(0.0, 1.0) for _ in range(n)])

    for _ in range(n_iters):
        Av = mat_vec(A, v)
        v_next = mat_vec(At, Av)
        nrm = norm2(v_next)
        if nrm < 1e-15:
            break
        v = [x / nrm for x in v_next]

    Av = mat_vec(A, v)
    sigma = norm2(Av)
    u = [x / sigma for x in Av] if sigma > 1e-15 else [1.0 if i == 0 else 0.0 for i in range(m)]
    return u, sigma, v


def truncated_svd(
    A: list[list[float]], k: int, n_iters: int = 250
) -> tuple[list[list[float]], list[float], list[list[float]]]:
    """Return U_k [m, k], S_k [k], Vt_k [k, n] via iterative deflation."""
    m, n = len(A), len(A[0])
    residual = [row[:] for row in A]
    U_cols: list[list[float]] = []
    S: list[float] = []
    Vt_rows: list[list[float]] = []

    for idx in range(k):
        u, sigma, v = top_singular_triplet(residual, n_iters=n_iters, seed=idx + 11)
        U_cols.append(u)
        S.append(sigma)
        Vt_rows.append(v)
        # Deflate: residual -= sigma * u v^T
        for i in range(m):
            su_i = sigma * u[i]
            for j in range(n):
                residual[i][j] -= su_i * v[j]

    U_k = [[U_cols[col][row] for col in range(k)] for row in range(m)]
    return U_k, S, Vt_rows


def reconstruct_from_svd(
    U_k: list[list[float]], S_k: list[float], Vt_k: list[list[float]]
) -> list[list[float]]:
    m = len(U_k)
    k = len(S_k)
    n = len(Vt_k[0])
    out = [[0.0] * n for _ in range(m)]
    for r in range(k):
        sr = S_k[r]
        for i in range(m):
            u_ir = U_k[i][r] * sr
            for j in range(n):
                out[i][j] += u_ir * Vt_k[r][j]
    return out


def demo_low_rank_compression() -> None:
    print("=" * 65)
    print("PART B: Low-Rank SVD Compression (Eckart-Young / LoRA Intuition)")
    print("=" * 65)
    rng = random.Random(99)
    m, n, true_rank = 12, 10, 2
    B_true = [[rng.gauss(0.0, 1.0) for _ in range(true_rank)] for _ in range(m)]
    A_true = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(true_rank)]
    W_clean = mat_mul(B_true, A_true)
    # Add small Gaussian noise
    W = [[W_clean[i][j] + rng.gauss(0.0, 0.03) for j in range(n)] for i in range(m)]

    full_norm = frobenius_norm(W)
    for k in [1, 2, 4, 8]:
        U_k, S_k, Vt_k = truncated_svd(W, k=k)
        W_k = reconstruct_from_svd(U_k, S_k, Vt_k)
        diff = [[W[i][j] - W_k[i][j] for j in range(n)] for i in range(m)]
        rel_err = frobenius_norm(diff) / full_norm
        params_full = m * n
        params_lora = k * (m + n)
        print(
            f"rank k={k}: rel_error = {rel_err:.4f}, "
            f"params = {params_lora}/{params_full} ({100*params_lora/params_full:.0f}%)"
        )
    print()


# ---------------------------------------------------------------------------
# 4. Conditioning & Pseudoinverse Stability
# ---------------------------------------------------------------------------

def svd_pseudoinverse_solve(
    A: list[list[float]], b: list[float], rcond: float = 1e-3
) -> tuple[list[float], float]:
    """Solve A x = b via truncated SVD pseudoinverse, dropping singular values < rcond * sigma_max."""
    rank_max = min(len(A), len(A[0]))
    U, S, Vt = truncated_svd(A, k=rank_max, n_iters=350)
    sigma_max = S[0]
    sigma_min = S[-1]
    kappa = sigma_max / max(sigma_min, 1e-15)

    n = len(A[0])
    x = [0.0] * n
    cutoff = rcond * sigma_max
    for r, sigma in enumerate(S):
        if sigma <= cutoff:
            continue
        u_col = [U[i][r] for i in range(len(A))]
        coeff = dot(u_col, b) / sigma
        for j in range(n):
            x[j] += coeff * Vt[r][j]
    return x, kappa


def demo_ill_conditioning() -> None:
    print("=" * 65)
    print("PART C: Ill-Conditioned System (kappa) & Truncated Pseudoinverse")
    print("=" * 65)
    A = [
        [1.0, 1.0],
        [1.0, 1.0001],
    ]
    b_clean = [2.0, 2.0001]     # true x = [1.0, 1.0]
    b_noisy = [2.0, 2.0011]     # tiny +0.001 perturbation in b[1]

    # Exact 2x2 inverse amplification
    det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    x_exact_noisy = [
        (A[1][1] * b_noisy[0] - A[0][1] * b_noisy[1]) / det,
        (-A[1][0] * b_noisy[0] + A[0][0] * b_noisy[1]) / det,
    ]
    x_svd_safe, kappa = svd_pseudoinverse_solve(A, b_noisy, rcond=1e-3)

    print(f"Condition number kappa(A) = {kappa:.1f}")
    print(f"True x (clean b):              [1.000, 1.000]")
    print(f"Naive inverse (0.001 noise):   [{x_exact_noisy[0]:.3f}, {x_exact_noisy[1]:.3f}]  <- explodes!")
    print(f"Truncated SVD pinv (rcond=1e-3): [{x_svd_safe[0]:.3f}, {x_svd_safe[1]:.3f}]  <- minimum-norm stable!")


if __name__ == "__main__":
    demo_vjp_vs_full_jacobian()
    demo_low_rank_compression()
    demo_ill_conditioning()
