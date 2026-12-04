"""
09.03 — Policy Gradients, GAE, Actor-Critic & PPO

Clean, self-contained ~180-line PyTorch PPO + GAE implementation solving CartPole.
Demonstrates:
  - Shared/separate Actor-Critic heads
  - Rollout collection with stored log_probs and values
  - Generalized Advantage Estimation (GAE)
  - Minibatch advantage normalization
  - PPO clipped surrogate objective + value loss + entropy bonus
"""

import math
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class CartPoleEnv:
    """Self-contained CartPole-v1 simulator (4D state, 2 discrete actions)."""

    def __init__(self, seed: int = 0) -> None:
        self.gravity, self.masscart, self.masspole = 9.8, 1.0, 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag, self.tau = 10.0, 0.02
        self.theta_limit = 12 * 2 * math.pi / 360
        self.x_limit = 2.4
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.state = self.rng.uniform(-0.05, 0.05, size=(4,)).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        cost, sint = math.cos(theta), math.sin(theta)
        temp = (force + self.polemass_length * theta_dot**2 * sint) / self.total_mass
        thetaacc = (self.gravity * sint - cost * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * cost**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * cost / self.total_mass
        x += self.tau * x_dot
        x_dot += self.tau * xacc
        theta += self.tau * theta_dot
        theta_dot += self.tau * thetaacc
        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1
        done = bool(abs(x) > self.x_limit or abs(theta) > self.theta_limit or self.steps >= 500)
        return self.state.copy(), 1.0, done


class ActorCritic(nn.Module):
    """Separate Actor (logits) and Critic (scalar V(s)) MLPs."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)                      # (B, act_dim)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()                    # (B,)
        log_prob = dist.log_prob(action)              # (B,)
        entropy = dist.entropy()                      # (B,)
        value = self.critic(obs).squeeze(-1)          # (B,)
        return action, log_prob, entropy, value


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

    Shapes:
      rewards:    (T,)
      values:     (T,)
      dones:      (T,)  1.0 if step t ended the episode, else 0.0
      next_value: scalar tensor V(s_T)
    Returns:
      advantages: (T,)
      returns:    (T,)  = advantages + values (target for critic)
    """
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.tensor(0.0, dtype=rewards.dtype, device=rewards.device)

    for t in reversed(range(T)):
        non_terminal = 1.0 - dones[t]
        next_v = next_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_v * non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def train_ppo(total_updates: int = 80, rollout_steps: int = 512, seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = CartPoleEnv(seed=seed)
    model = ActorCritic(obs_dim=4, act_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

    clip_eps = 0.2
    vf_coef = 0.5
    ent_coef = 0.01
    ppo_epochs = 4
    minibatch_size = 64

    obs = env.reset()
    ep_return = 0.0
    completed_returns: List[float] = []

    for update in range(1, total_updates + 1):
        obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []

        for _ in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                act, logp, _, val = model.get_action_and_value(obs_t)

            next_obs, rew, done = env.step(int(act.item()))
            obs_buf.append(obs)
            act_buf.append(act.squeeze(0))
            logp_buf.append(logp.squeeze(0))
            rew_buf.append(rew)
            done_buf.append(float(done))
            val_buf.append(val.squeeze(0))

            ep_return += rew
            if done:
                completed_returns.append(ep_return)
                ep_return = 0.0
                obs = env.reset()
            else:
                obs = next_obs

        with torch.no_grad():
            next_val = model.critic(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze()

        b_obs = torch.tensor(np.array(obs_buf), dtype=torch.float32)
        b_acts = torch.stack(act_buf)
        b_old_logp = torch.stack(logp_buf)
        b_rews = torch.tensor(rew_buf, dtype=torch.float32)
        b_dones = torch.tensor(done_buf, dtype=torch.float32)
        b_vals = torch.stack(val_buf)

        b_advs, b_rets = compute_gae(b_rews, b_vals, b_dones, next_val)

        # Multiple epochs of minibatch PPO updates on the collected rollout
        indices = np.arange(rollout_steps)
        for _ in range(ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, rollout_steps, minibatch_size):
                mb = indices[start : start + minibatch_size]
                _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[mb], b_acts[mb])

                # Per-minibatch advantage normalization stabilizes policy gradients
                mb_adv = b_advs[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                ratio = torch.exp(new_logp - b_old_logp[mb])
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * F.mse_loss(new_val, b_rets[mb])
                ent_loss = entropy.mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * ent_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if update % 10 == 0 and completed_returns:
            avg10 = float(np.mean(completed_returns[-10:]))
            print(f"Update {update:3d} | Recent10 Avg Return: {avg10:6.1f} | Entropy: {ent_loss.item():.3f}")


if __name__ == "__main__":
    train_ppo(total_updates=80)
