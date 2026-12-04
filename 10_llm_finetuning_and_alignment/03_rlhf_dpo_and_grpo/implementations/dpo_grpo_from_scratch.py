"""
From-Scratch RLHF, DPO & GRPO (DeepSeek-R1) Math & Gradients (Pure Python)
--------------------------------------------------------------------------
Zero external dependencies. Demonstrates:
1. Bradley-Terry preference probability P(y_w > y_l) = sigmoid(r_w - r_l).
2. DPO loss & exact analytical gradients wrt chosen/rejected policy log-probs,
   proving dL/d(logp_chosen) < 0 (pushes chosen up) and dL/d(logp_rejected) > 0
   (pushes rejected down), weighted by how wrong the implicit reward is.
3. GRPO (Group Relative Policy Optimization): sampling G rollouts per prompt,
   verifiable rewards, group-normalized advantage (zero Critic model),
   and unbiased k3 KL penalty estimator.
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


def bradley_terry_loss(r_chosen: float, r_rejected: float) -> float:
    """L_RM = -log sigmoid(r_chosen - r_rejected)"""
    diff = r_chosen - r_rejected
    return -math.log(max(sigmoid(diff), 1e-12))


def dpo_loss_and_grads(
    pi_logp_chosen: List[float],
    pi_logp_rejected: List[float],
    ref_logp_chosen: List[float],
    ref_logp_rejected: List[float],
    beta: float = 0.1,
) -> Tuple[float, List[float], List[float]]:
    """
    Direct Preference Optimization (Rafailov et al., 2023):
      h_i = beta * ((log pi(y_w|x) - log ref(y_w|x)) - (log pi(y_l|x) - log ref(y_l|x)))
      L_i = -log sigmoid(h_i)

    Gradients wrt policy log-probabilities:
      dL_i / d(log pi(y_w|x)) = -beta * (1 - sigmoid(h_i)) / N   (< 0 -> increases chosen prob)
      dL_i / d(log pi(y_l|x)) = +beta * (1 - sigmoid(h_i)) / N   (> 0 -> decreases rejected prob)
    """
    n = len(pi_logp_chosen)
    total_loss = 0.0
    grad_chosen: List[float] = []
    grad_rejected: List[float] = []

    for pi_w, pi_l, ref_w, ref_l in zip(
        pi_logp_chosen, pi_logp_rejected, ref_logp_chosen, ref_logp_rejected
    ):
        log_ratio_w = pi_w - ref_w
        log_ratio_l = pi_l - ref_l
        logits = beta * (log_ratio_w - log_ratio_l)
        prob_w_wins = sigmoid(logits)

        total_loss -= math.log(max(prob_w_wins, 1e-12))
        weight = beta * (1.0 - prob_w_wins) / n
        grad_chosen.append(-weight)
        grad_rejected.append(+weight)

    return total_loss / n, grad_chosen, grad_rejected


def grpo_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
    """
    Group Relative Policy Optimization (DeepSeekMath / DeepSeek-R1):
    Given G rollout rewards [R_1, ..., R_G] for a single prompt,
    A_i = (R_i - mean(R)) / (std(R) + eps).
    Zero Critic/Value network required!
    """
    g = len(rewards)
    mean_r = sum(rewards) / g
    var_r = sum((r - mean_r) ** 2 for r in rewards) / g
    std_r = math.sqrt(var_r)
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def schulman_k3_kl(logp_policy: float, logp_ref: float) -> float:
    """
    Unbiased non-negative KL estimator used in GRPO:
      r = pi_ref / pi_theta = exp(logp_ref - logp_policy)
      KL_k3 = r - log(r) - 1 >= 0
    """
    log_r = logp_ref - logp_policy
    r = math.exp(max(min(log_r, 20.0), -20.0))
    return r - log_r - 1.0


def grpo_loss_for_group(
    pi_logps: List[float],
    old_logps: List[float],
    ref_logps: List[float],
    rewards: List[float],
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> Tuple[float, List[float]]:
    """
    Computes scalar GRPO objective (to minimize) for G rollouts of one prompt:
      L_GRPO = -(1/G) * sum_i [ min(ratio_i * A_i, clip(ratio_i, 1-eps, 1+eps) * A_i) - kl_beta * KL_i ]
    """
    advs = grpo_advantages(rewards)
    g = len(rewards)
    total = 0.0

    for pi_lp, old_lp, ref_lp, adv in zip(pi_logps, old_logps, ref_logps, advs):
        ratio = math.exp(pi_lp - old_lp)
        clipped_ratio = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio))
        surrogate = min(ratio * adv, clipped_ratio * adv)
        kl = schulman_k3_kl(pi_lp, ref_lp)
        total -= surrogate - kl_beta * kl

    return total / g, advs


def demo() -> None:
    # 1. DPO demo
    loss, g_w, g_l = dpo_loss_and_grads(
        pi_logp_chosen=[-12.0, -8.0],
        pi_logp_rejected=[-11.0, -10.0],
        ref_logp_chosen=[-12.5, -8.5],
        ref_logp_rejected=[-11.0, -9.5],
        beta=0.1,
    )
    print(f"DPO loss: {loss:.4f}")
    print(f"  grad wrt chosen  (must be < 0): {g_w}")
    print(f"  grad wrt rejected(must be > 0): {g_l}")
    assert all(g < 0.0 for g in g_w) and all(g > 0.0 for g in g_l)

    # 2. GRPO demo (G=4 rollouts for a math prompt; 2 correct, 2 wrong)
    rewards = [1.0, 0.0, 1.0, 0.0]
    grpo_l, advs = grpo_loss_for_group(
        pi_logps=[-5.0, -5.2, -4.8, -5.1],
        old_logps=[-5.1, -5.1, -4.9, -5.0],
        ref_logps=[-5.3, -5.0, -5.0, -5.0],
        rewards=rewards,
    )
    print(f"\nGRPO group loss: {grpo_l:.4f}")
    print(f"  Group advantages (sum ~ 0): {[round(a, 3) for a in advs]}")
    assert abs(sum(advs)) < 1e-6


if __name__ == "__main__":
    demo()
