"""
Exercise 10.3.1: Implement DPO & GRPO Losses and Verify Gradient Directions
---------------------------------------------------------------------------
Your task:
1. Complete `dpo_loss_and_grads(...)`:
   - Compute `logits_i = beta * ((pi_w - ref_w) - (pi_l - ref_l))`
   - Loss: `mean(-log(sigmoid(logits_i)))`
   - Gradient wrt `pi_logp_chosen[i]`:   `-beta * (1 - sigmoid(logits_i)) / N`
   - Gradient wrt `pi_logp_rejected[i]`: `+beta * (1 - sigmoid(logits_i)) / N`
2. Complete `grpo_advantages(rewards, eps=1e-8)`:
   - `A_i = (R_i - mean(R)) / (std(R) + eps)` where `std` uses population variance (`1/G`).
3. Complete `grpo_loss_for_group(...)`:
   - Compute `ratio_i = exp(pi_lp - old_lp)` and `clipped_i = clip(ratio_i, 1-clip_eps, 1+clip_eps)`
   - Surrogate: `min(ratio_i * A_i, clipped_i * A_i)`
   - Schulman k3 KL: `r = exp(ref_lp - pi_lp)`, `kl_i = r - (ref_lp - pi_lp) - 1`
   - Objective to minimize: `-(1/G) * sum(surrogate_i - kl_beta * kl_i)`

Run `python exercises/verify_ex_01.py` to test gradient directions and numerical parity.
"""

from __future__ import annotations

import math
from typing import List, Tuple


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def dpo_loss_and_grads(
    pi_logp_chosen: List[float],
    pi_logp_rejected: List[float],
    ref_logp_chosen: List[float],
    ref_logp_rejected: List[float],
    beta: float = 0.1,
) -> Tuple[float, List[float], List[float]]:
    """Return (mean_dpo_loss, grad_wrt_chosen_logps, grad_wrt_rejected_logps)."""
    # TODO 1: Implement DPO loss and analytical gradients wrt pi_logp_chosen & pi_logp_rejected
    raise NotImplementedError("TODO 1: Implement dpo_loss_and_grads")


def grpo_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
    """Return group-normalized advantages A_i = (R_i - mean(R)) / (std(R) + eps)."""
    # TODO 2: Implement group-normalized advantages (no Critic model!)
    raise NotImplementedError("TODO 2: Implement grpo_advantages")


def grpo_loss_for_group(
    pi_logps: List[float],
    old_logps: List[float],
    ref_logps: List[float],
    rewards: List[float],
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> Tuple[float, List[float]]:
    """Return (grpo_loss, advantages)."""
    # TODO 3: Implement clipped GRPO surrogate + Schulman k3 KL penalty
    raise NotImplementedError("TODO 3: Implement grpo_loss_for_group")
