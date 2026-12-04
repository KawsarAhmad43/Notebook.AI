"""Verification suite for Ex 09.4.1: SAC Squashed Gaussian, Twin-Q Target, and QMIX Monotonicity."""

import math
import os
import sys
import torch
from torch.distributions import Normal

sys.path.insert(0, os.path.dirname(__file__))
from ex_01_sac_and_qmix import (  # noqa: E402
    MonotonicQMixer,
    sac_critic_target,
    squashed_gaussian_log_prob,
)


def test_squashed_log_prob() -> None:
    mu = torch.zeros(2, 2)
    std = torch.ones(2, 2)
    u = torch.tensor([[0.0, 0.0], [1.0, -1.0]])
    lp = squashed_gaussian_log_prob(mu, std, u, action_scale=2.0, eps=1e-6)
    assert lp.shape == (2,)
    # At u=0, tanh(0)=0, so correction per dim is -log(2.0 * 1.0)
    expected0 = 2 * (Normal(0.0, 1.0).log_prob(torch.tensor(0.0)).item() - math.log(2.0))
    assert abs(lp[0].item() - expected0) < 1e-4, f"Expected {expected0}, got {lp[0].item()}"


def test_sac_critic_target() -> None:
    r = torch.tensor([1.0, 2.0])
    d = torch.tensor([0.0, 1.0])
    q1 = torch.tensor([5.0, 10.0])
    q2 = torch.tensor([3.0, 12.0])
    logp = torch.tensor([-1.0, -2.0])
    out = sac_critic_target(r, d, q1, q2, logp, alpha=0.2, gamma=0.9)
    # idx 0: 1.0 + 0.9 * (3.0 - 0.2 * (-1.0)) = 1.0 + 0.9 * 3.2 = 3.88
    # idx 1: done=1 -> 2.0
    assert torch.allclose(out, torch.tensor([3.88, 2.0]), atol=1e-5), f"Got {out}"


def test_qmix_monotonicity() -> None:
    torch.manual_seed(0)
    mixer = MonotonicQMixer(n_agents=2, state_dim=3, embed_dim=8)
    state = torch.randn(5, 3)
    agent_qs = torch.randn(5, 2, requires_grad=True)
    q_tot = mixer(agent_qs, state)
    assert q_tot.shape == (5,)
    q_tot.sum().backward()
    assert torch.all(agent_qs.grad >= -1e-7), f"Monotonicity violated! grads={agent_qs.grad}"


if __name__ == "__main__":
    test_squashed_log_prob()
    test_sac_critic_target()
    test_qmix_monotonicity()
    print("All 09.04 verification tests passed!")
