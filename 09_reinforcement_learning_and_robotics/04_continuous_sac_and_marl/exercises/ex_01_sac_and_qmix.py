"""
Ex 09.4.1: Implement SAC squashed-Gaussian log-prob, Twin-Q soft Bellman target,
and QMIX monotonic mixing.

Complete the TODOs below, then run:
    python exercises/verify_ex_01.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


def squashed_gaussian_log_prob(
    mu: torch.Tensor,
    std: torch.Tensor,
    u: torch.Tensor,
    action_scale: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute log pi(a | s) where a = action_scale * tanh(u) and u ~ N(mu, std).

    Inputs:
      mu, std, u: shape (B, act_dim)

    Formula:
      log_prob = Normal(mu, std).log_prob(u) - log(action_scale * (1 - tanh(u)^2) + eps)
      return log_prob.sum(dim=-1)  # shape (B,)
    """
    raise NotImplementedError("Implement squashed_gaussian_log_prob")


def sac_critic_target(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    q1_next: torch.Tensor,
    q2_next: torch.Tensor,
    next_log_prob: torch.Tensor,
    alpha: float,
    gamma: float = 0.99,
) -> torch.Tensor:
    """
    Compute the Soft Actor-Critic Bellman target:
      soft_q_next = min(q1_next, q2_next) - alpha * next_log_prob
      target      = rewards + gamma * (1.0 - dones) * soft_q_next

    All inputs have shape (B,). Return shape (B,).
    """
    raise NotImplementedError("Implement sac_critic_target")


class MonotonicQMixer(nn.Module):
    """
    QMIX mixing network enforcing d(Q_tot) / d(Q_i) >= 0 via abs() weights.
    """

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 8) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        self.hyper_w1 = nn.Linear(state_dim, n_agents * embed_dim)
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Linear(state_dim, 1)

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        agent_qs: shape (B, n_agents)
        state:    shape (B, state_dim)
        Returns:  shape (B,)

        TODO:
          1. Compute w1 = torch.abs(self.hyper_w1(state)).view(B, n_agents, embed_dim)
             and b1 = self.hyper_b1(state).view(B, 1, embed_dim).
          2. hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)  # (B, 1, embed_dim)
          3. Compute w2 = torch.abs(self.hyper_w2(state)).view(B, embed_dim, 1)
             and b2 = self.hyper_b2(state).view(B, 1, 1).
          4. q_tot = torch.bmm(hidden, w2) + b2
          5. Return q_tot.view(B).
        """
        raise NotImplementedError("Implement MonotonicQMixer.forward")
