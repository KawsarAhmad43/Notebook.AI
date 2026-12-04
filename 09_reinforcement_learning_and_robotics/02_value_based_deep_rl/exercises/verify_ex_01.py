"""Verification suite for Ex 09.2.1: Double DQN, ReplayBuffer, and Polyak Update."""

import os
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from ex_01_double_dqn import (  # noqa: E402
    SimpleReplayBuffer,
    compute_double_dqn_targets,
    soft_update_target,
)


def test_replay_buffer() -> None:
    buf = SimpleReplayBuffer(capacity=100)
    for i in range(20):
        s = np.full(4, float(i), dtype=np.float32)
        buf.push(s, i % 2, 1.0, s + 1.0, i == 19)

    states, actions, rewards, next_states, dones = buf.sample(8)
    assert states.shape == (8, 4) and states.dtype == torch.float32
    assert actions.shape == (8,) and actions.dtype == torch.int64
    assert rewards.shape == (8,) and rewards.dtype == torch.float32
    assert next_states.shape == (8, 4) and next_states.dtype == torch.float32
    assert dones.shape == (8,) and dones.dtype == torch.float32


def test_double_dqn_targets() -> None:
    class FixedNet(nn.Module):
        def __init__(self, values: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("values", values)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.values.expand(x.shape[0], -1)

    # Online prefers action 0 (10.0 > 2.0); Target gives action 0 value 3.0 and action 1 value 9.0.
    # Standard DQN would pick max(target) = 9.0; Double DQN picks target[argmax(online)] = 3.0.
    online = FixedNet(torch.tensor([10.0, 2.0]))
    target = FixedNet(torch.tensor([3.0, 9.0]))

    rewards = torch.tensor([1.0, 1.0])
    next_states = torch.zeros(2, 4)
    dones = torch.tensor([0.0, 1.0])

    out = compute_double_dqn_targets(online, target, rewards, next_states, dones, gamma=0.9)
    assert out.shape == (2,)
    assert not out.requires_grad, "Targets must not track gradients!"
    assert torch.allclose(out, torch.tensor([1.0 + 0.9 * 3.0, 1.0])), f"Got {out}"


def test_soft_update() -> None:
    online = nn.Linear(4, 2)
    target = nn.Linear(4, 2)
    with torch.no_grad():
        for p in online.parameters():
            p.fill_(10.0)
        for p in target.parameters():
            p.fill_(0.0)

    soft_update_target(target, online, tau=0.1)
    for p in target.parameters():
        assert torch.allclose(p, torch.full_like(p, 1.0)), f"Expected 1.0, got {p}"


if __name__ == "__main__":
    test_replay_buffer()
    test_double_dqn_targets()
    test_soft_update()
    print("All 09.02 verification tests passed!")
