"""
Ex 09.2.1: Implement Double DQN target computation, ReplayBuffer sampling,
and Polyak target network updates in PyTorch.

Complete the TODOs below, then run:
    python exercises/verify_ex_01.py
"""

from collections import deque
import random
from typing import Deque, Tuple

import numpy as np
import torch
import torch.nn as nn


class SimpleReplayBuffer:
    """Circular replay buffer storing (s, a, r, s_next, done)."""

    def __init__(self, capacity: int = 10_000) -> None:
        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)

    def push(
        self, s: np.ndarray, a: int, r: float, s_next: np.ndarray, done: bool
    ) -> None:
        self.buffer.append((s, a, r, s_next, done))

    def sample(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample `batch_size` random transitions and return 5 tensors:
          - states:      float32, shape (B, obs_dim)
          - actions:     int64,   shape (B,)
          - rewards:     float32, shape (B,)
          - next_states: float32, shape (B, obs_dim)
          - dones:       float32, shape (B,)

        Hint:
          Use `random.sample(self.buffer, batch_size)` and `zip(*batch)`.
          Convert numpy arrays with `np.array(...)` before `torch.tensor(...)`.
        """
        raise NotImplementedError("Implement SimpleReplayBuffer.sample")

    def __len__(self) -> int:
        return len(self.buffer)


def compute_double_dqn_targets(
    online_net: nn.Module,
    target_net: nn.Module,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """
    Compute Double DQN Bellman targets without tracking gradients.

    Formula:
      a_best  = argmax_a Q_online(s', a)
      q_next  = Q_target(s', a_best)
      targets = rewards + gamma * (1.0 - dones) * q_next

    TODO:
      1. Wrap forward passes in `with torch.no_grad():`.
      2. Use `online_net(next_states).argmax(dim=1, keepdim=True)` to pick `a_best` of shape (B, 1).
      3. Use `target_net(next_states).gather(1, a_best).squeeze(1)` to get `q_next` of shape (B,).
      4. Return `rewards + gamma * (1.0 - dones) * q_next` of shape (B,).
    """
    raise NotImplementedError("Implement compute_double_dqn_targets")


def soft_update_target(
    target_net: nn.Module, online_net: nn.Module, tau: float = 0.005
) -> None:
    """
    Polyak-average target parameters toward online parameters in-place:
      p_target <- (1 - tau) * p_target + tau * p_online

    Hint:
      Use `with torch.no_grad():` and iterate over
      `zip(target_net.parameters(), online_net.parameters())`.
    """
    raise NotImplementedError("Implement soft_update_target")
