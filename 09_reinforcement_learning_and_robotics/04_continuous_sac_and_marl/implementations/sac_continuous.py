"""
09.04 — Continuous Control: Soft Actor-Critic (SAC) on Pendulum-v1

Implements:
  - Squashed Gaussian Actor: a = action_scale * tanh(u), u ~ N(mu, sigma)
    with exact Jacobian log-det correction:
      log pi(a|s) = log N(u; mu, sigma) - sum log(1 - tanh^2(u) + eps)
  - Twin Clipped Q-Critics (Q1, Q2) + Polyak target networks
  - Automatic entropy temperature (alpha) tuning toward target_entropy = -act_dim
  - Self-contained Pendulum-v1 physics simulator
"""

from collections import deque
import math
import random
from typing import Deque, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class PendulumEnv:
    """Self-contained Pendulum-v1 simulator (3D obs: cos, sin, thdot; 1D torque in [-2, 2])."""

    def __init__(self, seed: int = 0) -> None:
        self.max_speed = 8.0
        self.max_torque = 2.0
        self.dt = 0.05
        self.g = 10.0
        self.m = 1.0
        self.l = 1.0
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2, dtype=np.float32)
        self.steps = 0

    def reset(self) -> np.ndarray:
        th = self.rng.uniform(-math.pi, math.pi)
        thdot = self.rng.uniform(-1.0, 1.0)
        self.state = np.array([th, thdot], dtype=np.float32)
        self.steps = 0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        th, thdot = self.state
        return np.array([math.cos(th), math.sin(th), thdot], dtype=np.float32)

    @staticmethod
    def _angle_normalize(x: float) -> float:
        return ((x + math.pi) % (2 * math.pi)) - math.pi

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        th, thdot = float(self.state[0]), float(self.state[1])
        u = float(np.clip(action[0], -self.max_torque, self.max_torque))

        costs = self._angle_normalize(th) ** 2 + 0.1 * thdot**2 + 0.001 * (u**2)
        newthdot = thdot + (3 * self.g / (2 * self.l) * math.sin(th) + 3.0 / (self.m * self.l**2) * u) * self.dt
        newthdot = float(np.clip(newthdot, -self.max_speed, self.max_speed))
        newth = th + newthdot * self.dt

        self.state = np.array([newth, newthdot], dtype=np.float32)
        self.steps += 1
        done = self.steps >= 200
        return self._get_obs(), -costs, done


class SquashedGaussianActor(nn.Module):
    """Reparameterized Gaussian policy squashed through tanh."""

    def __init__(self, obs_dim: int, act_dim: int, action_scale: float = 2.0, hidden: int = 128) -> None:
        super().__init__()
        self.action_scale = action_scale
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden, act_dim)
        self.log_std_head = nn.Linear(hidden, act_dim)

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), -20.0, 2.0)
        std = log_std.exp()

        dist = Normal(mu, std)
        u = dist.rsample()  # reparameterized sample: gradients flow through mu and std
        tanh_u = torch.tanh(u)
        action = tanh_u * self.action_scale

        # Jacobian correction for y = tanh(u) and scaling by action_scale
        log_prob = dist.log_prob(u) - torch.log(self.action_scale * (1.0 - tanh_u.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=-1)  # (B,)
        return action, log_prob


class TwinQCritic(nn.Module):
    """Two independent Q-networks Q1(s, a) and Q2(s, a) to curb overestimation."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


def train_sac(episodes: int = 60, seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = PendulumEnv(seed=seed)
    obs_dim, act_dim = 3, 1
    actor = SquashedGaussianActor(obs_dim, act_dim, action_scale=2.0)
    critic = TwinQCritic(obs_dim, act_dim)
    critic_target = TwinQCritic(obs_dim, act_dim)
    critic_target.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)

    target_entropy = -float(act_dim)
    log_alpha = torch.zeros(1, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=3e-4)

    buffer: Deque[Tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]] = deque(maxlen=20_000)
    gamma, tau, batch_size = 0.99, 0.005, 64

    for ep in range(1, episodes + 1):
        obs = env.reset()
        ep_ret = 0.0
        done = False
        while not done:
            if len(buffer) < 500:
                act = np.random.uniform(-2.0, 2.0, size=(1,)).astype(np.float32)
            else:
                with torch.no_grad():
                    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    act_t, _ = actor.sample(obs_t)
                    act = act_t.squeeze(0).numpy()

            next_obs, rew, done = env.step(act)
            # Pendulum terminates only due to 200-step time limit (truncated), so bootstrap!
            buffer.append((obs, act, rew, next_obs, False))
            obs = next_obs
            ep_ret += rew

            if len(buffer) >= 500:
                batch = random.sample(buffer, batch_size)
                b_s, b_a, b_r, b_s2, b_d = zip(*batch)
                s = torch.tensor(np.array(b_s), dtype=torch.float32)
                a = torch.tensor(np.array(b_a), dtype=torch.float32)
                r = torch.tensor(b_r, dtype=torch.float32)
                s2 = torch.tensor(np.array(b_s2), dtype=torch.float32)
                d = torch.tensor(b_d, dtype=torch.float32)

                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    a2, logp2 = actor.sample(s2)
                    q1_t, q2_t = critic_target(s2, a2)
                    min_q_t = torch.min(q1_t, q2_t) - alpha * logp2
                    target_q = r + gamma * (1.0 - d) * min_q_t

                q1, q2 = critic(s, a)
                critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                critic_opt.zero_grad(); critic_loss.backward(); critic_opt.step()

                a_pi, logp_pi = actor.sample(s)
                q1_pi, q2_pi = critic(s, a_pi)
                actor_loss = (alpha * logp_pi - torch.min(q1_pi, q2_pi)).mean()
                actor_opt.zero_grad(); actor_loss.backward(); actor_opt.step()

                alpha_loss = -(log_alpha * (logp_pi + target_entropy).detach()).mean()
                alpha_opt.zero_grad(); alpha_loss.backward(); alpha_opt.step()

                with torch.no_grad():
                    for pt, p in zip(critic_target.parameters(), critic.parameters()):
                        pt.data.mul_(1.0 - tau).add_(tau * p.data)

        if ep % 10 == 0:
            print(f"Episode {ep:3d} | Return: {ep_ret:7.1f} | Alpha: {log_alpha.exp().item():.3f}")


if __name__ == "__main__":
    train_sac(episodes=60)
