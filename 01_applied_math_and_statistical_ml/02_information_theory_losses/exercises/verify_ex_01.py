"""
Verification suite for Exercise 01.2.1 (ex_01_kl_fit.py).
Run:
    python 01_applied_math_and_statistical_ml/02_information_theory_losses/exercises/verify_ex_01.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_kl_fit as ex  # noqa: E402


def test_identities() -> None:
    p = [0.8, 0.2]
    q = [0.4, 0.6]
    h_p = ex.entropy(p)
    h_pq = ex.cross_entropy(p, q)
    kl_pq = ex.kl_divergence(p, q)
    kl_qp = ex.kl_divergence(q, p)

    assert abs(h_pq - (h_p + kl_pq)) < 1e-9, "H(P, Q) must equal H(P) + KL(P||Q)"
    assert abs(kl_pq - kl_qp) > 0.02, "KL must be asymmetric for P != Q"

    jsd_pq = ex.js_divergence(p, q)
    jsd_qp = ex.js_divergence(q, p)
    assert abs(jsd_pq - jsd_qp) < 1e-9, "JSD must be symmetric"
    assert 0.0 <= jsd_pq <= math.log(2.0) + 1e-9, "JSD must be bounded by ln(2)"


def test_forward_vs_reverse_kl_fit() -> None:
    n_pts = 201
    grid_x = [-7.0 + 14.0 * i / (n_pts - 1) for i in range(n_pts)]

    def gpdf(x: float, m: float, s: float) -> float:
        return math.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2.0 * math.pi))

    raw = [0.5 * gpdf(x, -3.0, 0.7) + 0.5 * gpdf(x, 3.0, 0.7) for x in grid_x]
    total = sum(raw)
    p_vals = [v / total for v in raw]

    mu_f, sig_f = ex.fit_gaussian_kl(grid_x, p_vals, mode="forward", init_mu=1.0, init_log_sigma=0.0)
    mu_r, sig_r = ex.fit_gaussian_kl(grid_x, p_vals, mode="reverse", init_mu=1.0, init_log_sigma=0.0)

    assert abs(mu_f) < 0.3 and sig_f > 2.5, (
        f"Forward KL should cover both modes (mu~0, sigma>2.5), got mu={mu_f:.3f}, sigma={sig_f:.3f}"
    )
    assert abs(mu_r - 3.0) < 0.3 and sig_r < 1.1, (
        f"Reverse KL should lock onto right mode (mu~3, sigma<1.1), got mu={mu_r:.3f}, sigma={sig_r:.3f}"
    )


if __name__ == "__main__":
    tests = [
        ("Entropy / Cross-Entropy / KL / JSD Identities", test_identities),
        ("Forward KL vs Reverse KL Bimodal Fit", test_forward_vs_reverse_kl_fit),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print("\nAll 01.02 verification checks passed!")
