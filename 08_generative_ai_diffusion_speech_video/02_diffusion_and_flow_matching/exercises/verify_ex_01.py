"""Automated verification for Exercise 08.2.1 (DDPM & Flow Matching)."""

import torch
from ex_01_ddpm_and_flow import (
    q_sample,
    ddim_step,
    flow_matching_target_and_xt,
    apply_cfg,
)


def test_q_sample() -> None:
    torch.manual_seed(0)
    B, D = 1000, 4
    x_0 = torch.ones(B, D) * 3.0
    noise = torch.randn(B, D)
    alpha_bars = torch.tensor([0.9999, 0.5, 0.0001])

    # At t=0 -> almost x_0
    x_t0 = q_sample(x_0, torch.zeros(B, dtype=torch.long), alpha_bars, noise)
    assert torch.allclose(x_t0.mean(), torch.tensor(3.0), atol=0.05)

    # At t=2 -> almost pure noise (mean ~ 0, std ~ 1)
    x_t2 = q_sample(x_0, torch.full((B,), 2, dtype=torch.long), alpha_bars, noise)
    assert abs(x_t2.mean().item()) < 0.12
    assert abs(x_t2.std().item() - 1.0) < 0.1
    print("[PASS] test_q_sample")


def test_ddim_step_exact_recovery() -> None:
    # If eps_hat is exact, DDIM must recover x_0 at ab_prev=1.0
    x_0 = torch.tensor([[1.5, -2.0]])
    eps = torch.tensor([[0.4, 0.7]])
    ab_t = torch.tensor(0.36)
    ab_prev = torch.tensor(1.0)
    x_t = torch.sqrt(ab_t) * x_0 + torch.sqrt(1.0 - ab_t) * eps

    x_prev = ddim_step(x_t, eps, ab_t, ab_prev)
    assert torch.allclose(x_prev, x_0, atol=1e-5), f"Expected {x_0}, got {x_prev}"
    print("[PASS] test_ddim_step_exact_recovery")


def test_flow_matching() -> None:
    x_0 = torch.zeros(3, 2)
    x_1 = torch.ones(3, 2) * 4.0
    t = torch.tensor([0.0, 0.5, 1.0])
    x_t, v_target = flow_matching_target_and_xt(x_0, x_1, t)
    assert torch.allclose(x_t[0], x_0[0])
    assert torch.allclose(x_t[1], torch.ones(2) * 2.0)
    assert torch.allclose(x_t[2], x_1[2])
    assert torch.allclose(v_target, torch.ones(3, 2) * 4.0)
    print("[PASS] test_flow_matching")


def test_cfg_boundaries() -> None:
    u = torch.tensor([1.0, 2.0])
    c = torch.tensor([3.0, 6.0])
    assert torch.allclose(apply_cfg(u, c, w=0.0), u)
    assert torch.allclose(apply_cfg(u, c, w=1.0), c)
    assert torch.allclose(apply_cfg(u, c, w=2.0), torch.tensor([5.0, 10.0]))
    print("[PASS] test_cfg_boundaries")


if __name__ == "__main__":
    test_q_sample()
    test_ddim_step_exact_recovery()
    test_flow_matching()
    test_cfg_boundaries()
    print("All Ex 08.2.1 checks passed!")
