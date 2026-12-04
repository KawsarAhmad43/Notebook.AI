"""
Verification Suite for Exercise 10.3.1: DPO & GRPO Losses and Gradient Directions
Run: python exercises/verify_ex_01.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exercises.ex_01_dpo_grpo import (  # noqa: E402
    dpo_loss_and_grads,
    grpo_advantages,
    grpo_loss_for_group,
)
from implementations.dpo_grpo_from_scratch import (  # noqa: E402
    dpo_loss_and_grads as ref_dpo,
    grpo_loss_for_group as ref_grpo,
)


def test_dpo_loss_and_gradient_directions() -> None:
    pi_w = [-10.0, -8.0]
    pi_l = [-9.5, -9.0]
    ref_w = [-10.5, -8.5]
    ref_l = [-9.5, -8.5]

    loss, g_w, g_l = dpo_loss_and_grads(pi_w, pi_l, ref_w, ref_l, beta=0.1)
    exp_loss, exp_gw, exp_gl = ref_dpo(pi_w, pi_l, ref_w, ref_l, beta=0.1)

    assert abs(loss - exp_loss) < 1e-6, f"DPO loss mismatch: {loss} vs {exp_loss}"
    # Gradient descent subtracts grad: negative grad on chosen increases chosen log-prob!
    assert all(g < 0.0 for g in g_w), f"Expected negative grads on chosen, got {g_w}"
    # Positive grad on rejected decreases rejected log-prob!
    assert all(g > 0.0 for g in g_l), f"Expected positive grads on rejected, got {g_l}"

    for a, b in zip(g_w, exp_gw):
        assert abs(a - b) < 1e-6
    for a, b in zip(g_l, exp_gl):
        assert abs(a - b) < 1e-6

    # Verify finite-difference gradient check on first chosen sample
    eps = 1e-5
    loss_plus, _, _ = dpo_loss_and_grads([pi_w[0] + eps, pi_w[1]], pi_l, ref_w, ref_l, beta=0.1)
    loss_minus, _, _ = dpo_loss_and_grads([pi_w[0] - eps, pi_w[1]], pi_l, ref_w, ref_l, beta=0.1)
    fd_grad = (loss_plus - loss_minus) / (2 * eps)
    assert abs(fd_grad - g_w[0]) < 1e-6, f"Finite-diff grad mismatch: {fd_grad} vs {g_w[0]}"
    print("[PASS] test_dpo_loss_and_gradient_directions")


def test_grpo_advantages_and_loss() -> None:
    rewards = [1.0, 0.0, 1.0, 0.0]
    advs = grpo_advantages(rewards)
    assert abs(sum(advs)) < 1e-6, "Group advantages must have zero mean"
    assert advs[0] > 0.0 and advs[1] < 0.0, "Correct rollouts get +adv, wrong get -adv"
    assert abs(advs[0] - 1.0) < 1e-5 and abs(advs[1] + 1.0) < 1e-5

    pi_lp = [-4.0, -4.2, -3.9, -4.1]
    old_lp = [-4.1, -4.1, -4.0, -4.0]
    ref_lp = [-4.3, -4.0, -4.1, -4.0]

    loss, out_advs = grpo_loss_for_group(pi_lp, old_lp, ref_lp, rewards, clip_eps=0.2, kl_beta=0.04)
    exp_loss, exp_advs = ref_grpo(pi_lp, old_lp, ref_lp, rewards, clip_eps=0.2, kl_beta=0.04)
    assert abs(loss - exp_loss) < 1e-6, f"GRPO loss mismatch: {loss} vs {exp_loss}"
    for a, b in zip(out_advs, exp_advs):
        assert abs(a - b) < 1e-6

    # Check gradient direction wrt first (correct) vs second (wrong) rollout via finite diff
    eps = 1e-5
    lp_plus = list(pi_lp)
    lp_plus[0] += eps
    lp_minus = list(pi_lp)
    lp_minus[0] -= eps
    grad_correct = (
        grpo_loss_for_group(lp_plus, old_lp, ref_lp, rewards)[0]
        - grpo_loss_for_group(lp_minus, old_lp, ref_lp, rewards)[0]
    ) / (2 * eps)
    assert grad_correct < 0.0, "Correct rollout must get negative loss grad (increase prob)"
    print("[PASS] test_grpo_advantages_and_loss")


if __name__ == "__main__":
    test_dpo_loss_and_gradient_directions()
    test_grpo_advantages_and_loss()
    print("\nAll 10.03 verification checks passed!")
