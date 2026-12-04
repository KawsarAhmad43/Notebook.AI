"""
09.04 — Multi-Agent RL (MARL): CTDE & QMIX Monotonic Value Factorization

Demonstrates Centralized Training with Decentralized Execution (CTDE) on a
2-agent cooperative coordination game where Independent Q-Learning struggles
with non-stationarity and credit assignment, whereas QMIX factorizes the joint
Q_tot(s, a1, a2) monotonically from per-agent Q_i(o_i, a_i) using abs() weights:
    d(Q_tot) / d(Q_i) >= 0  for all agents i.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoAgentCoordinationGame:
    """
    One-step cooperative matrix game with a coordination trap:
      Payoff matrix R(a1, a2):
          a2=0   a2=1
      a1=0 [ +10,  -12 ]
      a1=1 [ -12,   +5 ]
    Optimal joint action is (0, 0) -> +10, but if Agent 1 explores a1=1, Agent 2
    gets -12 for playing a2=0, tempting Independent Q-Learning toward (1, 1).
    """

    def __init__(self) -> None:
        self.payoff = torch.tensor([[10.0, -12.0], [-12.0, 5.0]])

    def step(self, a1: int, a2: int) -> float:
        return float(self.payoff[a1, a2].item())


class AgentQNet(nn.Module):
    """Decentralized per-agent Q-network: obs (B, obs_dim) -> Q_i (B, n_actions)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class QMixNet(nn.Module):
    """
    QMIX Mixing Network (used ONLY during centralized training).
    Hypernetworks map global state `s` to strictly non-negative mixing weights
    via `torch.abs(...)`, guaranteeing monotonicity:
        argmax_{a1, a2} Q_tot(s, a1, a2) == (argmax_{a1} Q_1, argmax_{a2} Q_2).
    """

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 16) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim

        self.hyper_w1 = nn.Linear(state_dim, n_agents * embed_dim)
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        agent_qs: (B, n_agents) chosen Q_i(o_i, a_i) for each agent
        state:    (B, state_dim) global state
        Returns:  (B,) joint Q_tot
        """
        B = agent_qs.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(B, 1, self.embed_dim)

        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)  # (B, 1, embed_dim)

        w2 = torch.abs(self.hyper_w2(state)).view(B, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)

        q_tot = torch.bmm(hidden, w2) + b2  # (B, 1, 1)
        return q_tot.view(B)


def demo_qmix() -> None:
    torch.manual_seed(42)
    game = TwoAgentCoordinationGame()
    agent1 = AgentQNet(obs_dim=2, n_actions=2)
    agent2 = AgentQNet(obs_dim=2, n_actions=2)
    mixer = QMixNet(n_agents=2, state_dim=2)

    opt = torch.optim.Adam(
        list(agent1.parameters()) + list(agent2.parameters()) + list(mixer.parameters()),
        lr=1e-2,
    )

    # All 4 joint action pairs in a batch so centralized training sees full joint payoff
    obs = torch.ones(4, 2)
    state = torch.ones(4, 2)
    a1_idx = torch.tensor([0, 0, 1, 1])
    a2_idx = torch.tensor([0, 1, 0, 1])
    rewards = torch.tensor([game.step(int(a1), int(a2)) for a1, a2 in zip(a1_idx, a2_idx)])

    for step in range(200):
        q1 = agent1(obs).gather(1, a1_idx.unsqueeze(1)).squeeze(1)
        q2 = agent2(obs).gather(1, a2_idx.unsqueeze(1)).squeeze(1)
        q_tot = mixer(torch.stack([q1, q2], dim=-1), state)
        loss = F.mse_loss(q_tot, rewards)
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        q1_eval = agent1(obs[:1])[0]
        q2_eval = agent2(obs[:1])[0]
        print("Learned Agent 1 Q-values:", q1_eval.tolist(), "-> greedy:", int(q1_eval.argmax()))
        print("Learned Agent 2 Q-values:", q2_eval.tolist(), "-> greedy:", int(q2_eval.argmax()))
        print("Final joint payoff:", game.step(int(q1_eval.argmax()), int(q2_eval.argmax())))


if __name__ == "__main__":
    demo_qmix()
