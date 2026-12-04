"""
09.02 — Value-Based Deep RL: Double DQN, Replay Buffer & Target Networks

Clean PyTorch implementation solving CartPole-v1. Includes a self-contained
CartPole physics environment (matching OpenAI Gym/Gymnasium equations) so this
script runs with just PyTorch + NumPy even if gymnasium is not installed.
"""

from collections import deque
import math
import random
from typing import Deque, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CartPoleEnv:
    """Self-contained CartPole-v1 physics simulator (4D state, 2 actions)."""

    def __init__(self, seed: int = 0) -> None:
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5  # half-pole length
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.theta_threshold_radians = 12 * 2 * math.pi / 360
        self.x_threshold = 2.4
        self.rng = np.random.default_rng(seed)
        self.state: np.ndarray = np.zeros(4, dtype=np.float32)
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.state = self.rng.uniform(-0.05, 0.05, size=(4,)).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        costheta = math.cos(theta)
        sintheta = math.sin(theta)

        temp = (force + self.polemass_length * theta_dot**2 * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1

        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )
        truncated = self.steps >= 500
        done = terminated or truncated
        # Note: in CartPole-v1, reward is +1.0 for every step taken (including terminal).
        # For bootstrapping, `terminated` (failure) means 0 future value, while
        # `truncated` (500-step time limit) technically still has future value,
        # though standard CartPole-v1 treats done=terminated for the Q-target mask.
        return self.state.copy(), 1.0, done


class ReplayBuffer:
    """Fixed-capacity circular buffer storing transitions (s, a, r, s', done)."""

    def __init__(self, capacity: int = 50_000) -> None:
        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)

    def push(
        self, s: np.ndarray, a: int, r: float, s_next: np.ndarray, done: bool
    ) -> None:
        self.buffer.append((s, a, r, s_next, done))

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=device),       # (B, obs_dim)
            torch.tensor(actions, dtype=torch.int64, device=device),                  # (B,)
            torch.tensor(rewards, dtype=torch.float32, device=device),                # (B,)
            torch.tensor(np.array(next_states), dtype=torch.float32, device=device),  # (B, obs_dim)
            torch.tensor(dones, dtype=torch.float32, device=device),                  # (B,)
        )

    def __len__(self) -> int:
        return len(self.buffer)


class QNetwork(nn.Module):
    """Standard MLP Q-Network: state (B, obs_dim) -> Q-values (B, act_dim)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Dueling DQN: Q(s, a) = V(s) + (A(s, a) - mean_a A(s, a))."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(hidden, 1)
        self.adv_head = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        v = self.value_head(h)                          # (B, 1)
        a = self.adv_head(h)                            # (B, act_dim)
        return v + (a - a.mean(dim=-1, keepdim=True))   # (B, act_dim)


def compute_double_dqn_loss(
    online_net: nn.Module,
    target_net: nn.Module,
    batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    gamma: float = 0.99,
) -> torch.Tensor:
    """Compute Huber (Smooth L1) loss using Double DQN targets."""
    states, actions, rewards, next_states, dones = batch

    # Q(s, a) for the actions actually taken: shape (B,)
    q_pred = online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        # Double DQN: online_net selects best action, target_net evaluates it.
        best_next_actions = online_net(next_states).argmax(dim=1, keepdim=True)  # (B, 1)
        next_q = target_net(next_states).gather(1, best_next_actions).squeeze(1) # (B,)
        targets = rewards + gamma * (1.0 - dones) * next_q

    return F.smooth_l1_loss(q_pred, targets)


def soft_update(target_net: nn.Module, online_net: nn.Module, tau: float = 0.005) -> None:
    """Polyak averaging: theta_target <- tau * theta_online + (1 - tau) * theta_target."""
    with torch.no_grad():
        for p_tgt, p_onl in zip(target_net.parameters(), online_net.parameters()):
            p_tgt.data.mul_(1.0 - tau).add_(tau * p_onl.data)


def train_dqn(
    episodes: int = 300,
    dueling: bool = False,
    seed: int = 42,
    device_str: Optional[str] = None,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    env = CartPoleEnv(seed=seed)
    obs_dim, act_dim = 4, 2

    NetCls = DuelingQNetwork if dueling else QNetwork
    online_net = NetCls(obs_dim, act_dim).to(device)
    target_net = NetCls(obs_dim, act_dim).to(device)
    target_net.load_state_dict(online_net.state_dict())

    optimizer = torch.optim.Adam(online_net.parameters(), lr=1e-3)
    buffer = ReplayBuffer(capacity=20_000)

    batch_size = 64
    gamma = 0.99
    eps_start, eps_end, eps_decay_steps = 1.0, 0.05, 5_000
    total_steps = 0
    recent_returns: Deque[float] = deque(maxlen=20)

    for ep in range(1, episodes + 1):
        s = env.reset()
        ep_ret = 0.0
        done = False
        while not done:
            eps = max(eps_end, eps_start - (eps_start - eps_end) * (total_steps / eps_decay_steps))
            if random.random() < eps:
                a = random.randrange(act_dim)
            else:
                with torch.no_grad():
                    s_t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                    a = int(online_net(s_t).argmax(dim=1).item())

            s_next, r, done = env.step(a)
            buffer.push(s, a, r, s_next, done)
            s = s_next
            ep_ret += r
            total_steps += 1

            if len(buffer) >= 500:
                batch = buffer.sample(batch_size, device)
                loss = compute_double_dqn_loss(online_net, target_net, batch, gamma=gamma)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online_net.parameters(), max_norm=10.0)
                optimizer.step()
                soft_update(target_net, online_net, tau=0.005)

        recent_returns.append(ep_ret)
        if ep % 50 == 0 or (len(recent_returns) == 20 and np.mean(recent_returns) >= 475.0):
            avg = float(np.mean(recent_returns))
            print(f"Episode {ep:3d} | Steps {total_steps:6d} | Eps {eps:.2f} | Avg20 Return: {avg:6.1f}")
            if len(recent_returns) == 20 and avg >= 475.0:
                print("Solved CartPole-v1!")
                break


if __name__ == "__main__":
    train_dqn(episodes=300, dueling=False)
