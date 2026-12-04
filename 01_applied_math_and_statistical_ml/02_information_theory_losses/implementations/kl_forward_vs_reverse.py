"""
01.02 — Entropy, Cross-Entropy, KL/JSD & Mutual Information (Pure Python)

Demonstrates:
1. Discrete Entropy H(P), Cross-Entropy H(P, Q), KL(P||Q), KL(Q||P), and JSD(P||Q).
2. Mutual Information I(X; Y) between correlated vs independent variables.
3. Fitting a unimodal Gaussian Q = N(mu, sigma^2) to a bimodal mixture P:
   - Forward KL: KL(P || Q) -> mode-covering (mean-seeking, wide sigma)
   - Reverse KL: KL(Q || P) -> mode-seeking (zero-forcing, locks onto one peak)
"""

import math


EPS = 1e-12


def entropy(p: list[float], base: float = math.e) -> float:
    return -sum(pi * math.log(pi, base) for pi in p if pi > 0.0)


def cross_entropy(p: list[float], q: list[float], base: float = math.e) -> float:
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            total -= pi * math.log(max(qi, EPS), base)
    return total


def kl_divergence(p: list[float], q: list[float], base: float = math.e) -> float:
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            total += pi * math.log(pi / max(qi, EPS), base)
    return total


def js_divergence(p: list[float], q: list[float], base: float = math.e) -> float:
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    return 0.5 * kl_divergence(p, m, base) + 0.5 * kl_divergence(q, m, base)


def mutual_information(joint: list[list[float]]) -> float:
    """Compute I(X; Y) = sum_{x,y} P(x,y) log( P(x,y) / (P(x) P(y)) )."""
    rows, cols = len(joint), len(joint[0])
    px = [sum(joint[r][c] for c in range(cols)) for r in range(rows)]
    py = [sum(joint[r][c] for r in range(rows)) for c in range(cols)]
    mi = 0.0
    for r in range(rows):
        for c in range(cols):
            pxy = joint[r][c]
            if pxy > 0.0:
                mi += pxy * math.log(pxy / max(px[r] * py[c], EPS))
    return mi


def gaussian_pdf(x: float, mu: float, sigma: float) -> float:
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def bimodal_target(grid_x: list[float]) -> list[float]:
    raw = [0.5 * gaussian_pdf(x, -3.0, 0.7) + 0.5 * gaussian_pdf(x, 3.0, 0.7) for x in grid_x]
    total = sum(raw)
    return [v / total for v in raw]


def q_distribution(grid_x: list[float], mu: float, log_sigma: float) -> list[float]:
    sigma = math.exp(log_sigma)
    raw = [gaussian_pdf(x, mu, sigma) for x in grid_x]
    total = sum(raw)
    return [v / max(total, EPS) for v in raw]


def fit_gaussian_kl(
    grid_x: list[float],
    p_vals: list[float],
    mode: str,
    init_mu: float = 1.0,
    init_log_sigma: float = 0.0,
    lr: float = 0.1,
    steps: int = 350,
) -> tuple[float, float, float]:
    """Optimize Q = N(mu, sigma^2) to minimize Forward KL(P||Q) or Reverse KL(Q||P)."""
    mu = init_mu
    log_sigma = init_log_sigma
    h = 1e-4

    def loss_fn(m: float, ls: float) -> float:
        q_vals = q_distribution(grid_x, m, ls)
        if mode == "forward":
            return kl_divergence(p_vals, q_vals)
        if mode == "reverse":
            return kl_divergence(q_vals, p_vals)
        raise ValueError(f"Unknown mode: {mode}")

    for _ in range(steps):
        grad_mu = (loss_fn(mu + h, log_sigma) - loss_fn(mu - h, log_sigma)) / (2.0 * h)
        grad_ls = (loss_fn(mu, log_sigma + h) - loss_fn(mu, log_sigma - h)) / (2.0 * h)
        mu -= lr * grad_mu
        log_sigma -= lr * grad_ls

    return mu, math.exp(log_sigma), loss_fn(mu, log_sigma)


def ascii_density_plot(grid_x: list[float], p: list[float], q_fwd: list[float], q_rev: list[float]) -> None:
    print("ASCII Density Slice (x from -6 to +6):")
    print("  x     | P(x) target | Q_fwd (covers) | Q_rev (seeks mode)")
    print("  ------+-------------+----------------+-------------------")
    for idx in range(0, len(grid_x), 15):
        x = grid_x[idx]
        bar_p = "#" * int(round(p[idx] * 250))
        bar_f = "*" * int(round(q_fwd[idx] * 250))
        bar_r = "+" * int(round(q_rev[idx] * 250))
        print(f"  {x:5.2f} | {bar_p:<11s} | {bar_f:<14s} | {bar_r}")


def main() -> None:
    p = [0.9, 0.1]
    q = [0.5, 0.5]
    print("=" * 65)
    print("PART A: Entropy, Cross-Entropy, KL Asymmetry & JSD (nats)")
    print("=" * 65)
    print(f"H(P)       = {entropy(p):.4f}")
    print(f"H(P, Q)    = {cross_entropy(p, q):.4f}")
    print(f"KL(P || Q) = {kl_divergence(p, q):.4f}  (check: H(P)+KL(P||Q) = {entropy(p)+kl_divergence(p,q):.4f})")
    print(f"KL(Q || P) = {kl_divergence(q, p):.4f}  <- Notice asymmetry!")
    print(f"JSD(P, Q)  = {js_divergence(p, q):.4f}  (symmetric, bounded by ln(2)={math.log(2):.4f})\n")

    print("=" * 65)
    print("PART B: Mutual Information I(X; Y)")
    print("=" * 65)
    joint_indep = [[0.25, 0.25], [0.25, 0.25]]
    joint_corr = [[0.49, 0.01], [0.01, 0.49]]
    print(f"I(X; Y) independent = {mutual_information(joint_indep):.4f} nats")
    print(f"I(X; Y) correlated  = {mutual_information(joint_corr):.4f} nats\n")

    print("=" * 65)
    print("PART C: Forward KL vs Reverse KL on Bimodal Target P")
    print("=" * 65)
    n_pts = 201
    grid_x = [-7.0 + 14.0 * i / (n_pts - 1) for i in range(n_pts)]
    p_vals = bimodal_target(grid_x)

    mu_f, sig_f, loss_f = fit_gaussian_kl(grid_x, p_vals, mode="forward", init_mu=1.0, init_log_sigma=0.0)
    mu_r, sig_r, loss_r = fit_gaussian_kl(grid_x, p_vals, mode="reverse", init_mu=1.0, init_log_sigma=0.0)

    print(f"Forward KL(P||Q): mu = {mu_f:6.3f}, sigma = {sig_f:5.3f}, KL = {loss_f:.4f} (mode-covering)")
    print(f"Reverse KL(Q||P): mu = {mu_r:6.3f}, sigma = {sig_r:5.3f}, KL = {loss_r:.4f} (mode-seeking)\n")

    q_fwd = q_distribution(grid_x, mu_f, math.log(sig_f))
    q_rev = q_distribution(grid_x, mu_r, math.log(sig_r))
    ascii_density_plot(grid_x, p_vals, q_fwd, q_rev)


if __name__ == "__main__":
    main()
