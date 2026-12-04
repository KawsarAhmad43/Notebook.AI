"""
Pure PyTorch DPO, ORPO & GRPO Losses with Gradient Verification
---------------------------------------------------------------
Implements production-ready tensorized losses:
1. `dpo_loss`: Direct Preference Optimization with frozen reference log-probs.
2. `orpo_loss`: Odds-Ratio Preference Optimization (reference-free, combined SFT + OR).
3. `grpo_loss`: DeepSeek-R1 Group Relative Policy Optimization with group-normalized
   advantages, PPO-style ratio clipping, and Schulman k3 KL penalty.
"""

from __future__ import annotations

from typing import Tuple

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None


def dpo_loss(
    policy_chosen_logps: "torch.Tensor",
    policy_rejected_logps: "torch.Tensor",
    ref_chosen_logps: "torch.Tensor",
    ref_rejected_logps: "torch.Tensor",
    beta: float = 0.1,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """
    All inputs are 1D tensors of shape [B] containing sequence-level log-probs
    (sum of token log-probs over the assistant response).

    Returns: (loss, chosen_rewards, rejected_rewards)
    """
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps
    logits = beta * (chosen_logratios - rejected_logratios)
    losses = -F.logsigmoid(logits)

    chosen_rewards = beta * chosen_logratios.detach()
    rejected_rewards = beta * rejected_logratios.detach()
    return losses.mean(), chosen_rewards, rejected_rewards


def orpo_loss(
    policy_chosen_avg_logps: "torch.Tensor",
    policy_rejected_avg_logps: "torch.Tensor",
    sft_nll_chosen: "torch.Tensor",
    lambda_or: float = 0.1,
) -> "torch.Tensor":
    """
    ORPO (Hong et al., 2024): Reference-free alignment combining SFT loss with
    log-odds ratio penalty between chosen and rejected responses.
    """
    # log_odds(y) = log(P(y)) - log(1 - P(y))
    log_p_w = policy_chosen_avg_logps
    log_p_l = policy_rejected_avg_logps
    log_odds_w = log_p_w - torch.log1p(-torch.exp(log_p_w).clamp(max=1.0 - 1e-7))
    log_odds_l = log_p_l - torch.log1p(-torch.exp(log_p_l).clamp(max=1.0 - 1e-7))
    or_loss = -F.logsigmoid(log_odds_w - log_odds_l)
    return (sft_nll_chosen + lambda_or * or_loss).mean()


def grpo_loss(
    policy_logps: "torch.Tensor",
    old_logps: "torch.Tensor",
    ref_logps: "torch.Tensor",
    rewards: "torch.Tensor",
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    GRPO objective over a batch of B prompts with G rollouts each.
    Inputs:
      policy_logps: [B, G] current policy sequence log-probs (requires_grad=True)
      old_logps:    [B, G] rollout-time policy log-probs (detached)
      ref_logps:    [B, G] frozen SFT reference log-probs (detached)
      rewards:      [B, G] verifiable outcome rewards (e.g., 1.0 or 0.0)

    Returns: (scalar_loss, advantages [B, G])
    """
    mean_r = rewards.mean(dim=-1, keepdim=True)
    std_r = rewards.std(dim=-1, unbiased=False, keepdim=True)
    advantages = (rewards - mean_r) / (std_r + 1e-8)

    ratios = torch.exp(policy_logps - old_logps)
    clipped = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps)
    surrogate = torch.min(ratios * advantages, clipped * advantages)

    # Schulman k3 unbiased non-negative KL estimator: r - log(r) - 1
    log_r = ref_logps - policy_logps
    kl = torch.exp(torch.clamp(log_r, -20.0, 20.0)) - log_r - 1.0

    loss = -(surrogate - kl_beta * kl).mean()
    return loss, advantages


def demo_pytorch() -> None:
    if torch is None:
        print("PyTorch not installed in this environment. Install `torch` to run this demo.")
        return

    pi_w = torch.tensor([-10.0, -8.0], requires_grad=True)
    pi_l = torch.tensor([-9.5, -9.0], requires_grad=True)
    ref_w = torch.tensor([-10.5, -8.5])
    ref_l = torch.tensor([-9.5, -8.5])

    loss, r_w, r_l = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1)
    loss.backward()
    assert (pi_w.grad < 0).all(), "DPO must push chosen log-probs UP (negative loss grad)"
    assert (pi_l.grad > 0).all(), "DPO must push rejected log-probs DOWN (positive loss grad)"
    print(f"PyTorch DPO loss={loss.item():.4f}, grad_chosen={pi_w.grad.tolist()}, grad_rejected={pi_l.grad.tolist()}")

    p_lp = torch.tensor([[-4.0, -4.2, -3.9, -4.1]], requires_grad=True)
    o_lp = p_lp.detach().clone()
    r_lp = torch.tensor([[-4.3, -4.0, -4.1, -4.0]])
    rew = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    g_loss, adv = grpo_loss(p_lp, o_lp, r_lp, rew)
    g_loss.backward()
    print(f"PyTorch GRPO loss={g_loss.item():.4f}, advantages={adv.tolist()}")


if __name__ == "__main__":
    demo_pytorch()
