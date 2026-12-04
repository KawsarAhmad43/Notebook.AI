"""Verification suite for Ex 09.3.1: GAE, Advantage Normalization, and PPO Clipped Loss."""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(__file__))
from ex_01_ppo_gae import compute_gae, normalize_advantages, ppo_clipped_loss  # noqa: E402


def test_compute_gae() -> None:
    rewards = torch.tensor([1.0, 1.0, 1.0])
    values = torch.tensor([0.5, 0.6, 0.7])
    dones = torch.tensor([0.0, 1.0, 0.0])  # step 1 ends an episode!
    next_value = torch.tensor(0.8)
    gamma, lam = 0.9, 0.5

    # Manual check backwards:
    # t=2: non_term=1, next_v=0.8 -> delta2 = 1 + 0.9*0.8 - 0.7 = 1.02 -> A2 = 1.02
    # t=1: non_term=0 (done!), -> delta1 = 1 + 0 - 0.6 = 0.4 -> A1 = 0.4 (no carry from t=2!)
    # t=0: non_term=1, next_v=0.6 -> delta0 = 1 + 0.9*0.6 - 0.5 = 1.04 -> A0 = 1.04 + 0.9*0.5*0.4 = 1.22
    adv, ret = compute_gae(rewards, values, dones, next_value, gamma=gamma, gae_lambda=lam)
    expected_adv = torch.tensor([1.22, 0.40, 1.02])
    assert torch.allclose(adv, expected_adv, atol=1e-5), f"Expected {expected_adv}, got {adv}"
    assert torch.allclose(ret, expected_adv + values, atol=1e-5)


def test_normalize_advantages() -> None:
    adv = torch.tensor([1.0, 2.0, 3.0, 4.0])
    norm = normalize_advantages(adv)
    assert abs(norm.mean().item()) < 1e-6
    assert abs(norm.std(unbiased=False).item() - 1.0) < 1e-5


def test_ppo_clipped_loss() -> None:
    # Case 1: Positive advantage (+2.0), ratio = e^0.5 ~= 1.6487 > 1.2 -> clipped at 1.2
    old_lp = torch.tensor([0.0])
    new_lp = torch.tensor([0.5])
    adv = torch.tensor([2.0])
    loss_pos = ppo_clipped_loss(new_lp, old_lp, adv, clip_eps=0.2)
    assert torch.allclose(loss_pos, torch.tensor(-1.2 * 2.0), atol=1e-5), f"Got {loss_pos}"

    # Case 2: Negative advantage (-2.0), ratio = e^-0.5 ~= 0.6065 < 0.8 -> clipped at 0.8
    # L_CLIP = min(0.6065 * -2, 0.8 * -2) = min(-1.213, -1.6) = -1.6 -> loss = +1.6
    new_lp_neg = torch.tensor([-0.5])
    adv_neg = torch.tensor([-2.0])
    loss_neg = ppo_clipped_loss(new_lp_neg, old_lp, adv_neg, clip_eps=0.2)
    assert torch.allclose(loss_neg, torch.tensor(1.6), atol=1e-5), f"Got {loss_neg}"


if __name__ == "__main__":
    test_compute_gae()
    test_normalize_advantages()
    test_ppo_clipped_loss()
    print("All 09.03 verification tests passed!")
