"""
Ex 09.3.1: Implement GAE, advantage normalization, and PPO clipped surrogate loss.

Complete the TODOs below, then run:
    python exercises/verify_ex_01.py
"""

from typing import Tuple
import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute Generalized Advantage Estimation (GAE) over a rollout of length T.

    Inputs:
      rewards:    shape (T,)
      values:     shape (T,)
      dones:      shape (T,)  1.0 if step t ended the episode, else 0.0
      next_value: scalar tensor V(s_T)

    TODO:
      Iterate backwards `t = T - 1` down to `0`:
        non_terminal = 1.0 - dones[t]
        next_v       = next_value if t == T - 1 else values[t + 1]
        delta        = rewards[t] + gamma * next_v * non_terminal - values[t]
        last_gae     = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae
      Return `(advantages, advantages + values)`.
    """
    raise NotImplementedError("Implement compute_gae")


def normalize_advantages(advantages: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Normalize advantages to zero mean and unit standard deviation:
      (adv - adv.mean()) / (adv.std(unbiased=False) + eps)
    """
    raise NotImplementedError("Implement normalize_advantages")


def ppo_clipped_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    """
    Compute the PPO-Clip policy loss (to be MINIMIZED).

    Formula:
      ratio = exp(new_log_probs - old_log_probs)
      surr1 = ratio * advantages
      surr2 = clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
      L_CLIP = mean(min(surr1, surr2))
      return -L_CLIP  (negative because optimizers minimize loss, whereas we maximize L_CLIP)

    Note: `-min(surr1, surr2)` is mathematically identical to `max(-surr1, -surr2)`.
    """
    raise NotImplementedError("Implement ppo_clipped_loss")
