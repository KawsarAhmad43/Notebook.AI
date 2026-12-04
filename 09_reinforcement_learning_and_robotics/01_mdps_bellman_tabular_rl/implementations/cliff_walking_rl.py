"""
09.01 — Tabular RL: CliffWalking Environment, SARSA vs Q-Learning

Pure Python (standard library only) implementation so you can run it anywhere
and inspect every Q-table update without framework overhead.

Grid layout (4 rows x 12 cols = 48 states):
  Row 0: .  .  .  .  .  .  .  .  .  .  .  .
  Row 1: .  .  .  .  .  .  .  .  .  .  .  .
  Row 2: .  .  .  .  .  .  .  .  .  .  .  .
  Row 3: S  C  C  C  C  C  C  C  C  C  C  G

S = Start (3, 0), G = Goal (3, 11), C = Cliff (3, 1..10).
Stepping into C gives reward -100 and resets the agent to S (episode continues
in standard Sutton & Barto CliffWalking, or terminates in some variants; here we
follow Sutton & Barto: reset to S with -100, episode ends only at G).
"""

import random
from typing import Dict, List, Tuple


ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # 0: Up, 1: Right, 2: Down, 3: Left
ACTION_NAMES = ["U", "R", "D", "L"]


class CliffWalkingEnv:
    """4x12 CliffWalking gridworld matching Sutton & Barto Example 6.6."""

    def __init__(self, rows: int = 4, cols: int = 12) -> None:
        self.rows = rows
        self.cols = cols
        self.start = (rows - 1, 0)
        self.goal = (rows - 1, cols - 1)
        self.cliff = {(rows - 1, c) for c in range(1, cols - 1)}
        self.state = self.start

    @property
    def num_states(self) -> int:
        return self.rows * self.cols

    @property
    def num_actions(self) -> int:
        return len(ACTIONS)

    def state_to_idx(self, pos: Tuple[int, int]) -> int:
        return pos[0] * self.cols + pos[1]

    def idx_to_state(self, idx: int) -> Tuple[int, int]:
        return divmod(idx, self.cols)

    def reset(self) -> int:
        self.state = self.start
        return self.state_to_idx(self.state)

    def step(self, action: int) -> Tuple[int, float, bool]:
        dr, dc = ACTIONS[action]
        r, c = self.state
        nr = max(0, min(self.rows - 1, r + dr))
        nc = max(0, min(self.cols - 1, c + dc))
        next_pos = (nr, nc)

        if next_pos in self.cliff:
            # Cliff penalty: -100 and bounce back to start; episode continues.
            self.state = self.start
            return self.state_to_idx(self.state), -100.0, False

        self.state = next_pos
        done = next_pos == self.goal
        return self.state_to_idx(self.state), -1.0, done


def epsilon_greedy(
    q_table: List[List[float]], state: int, epsilon: float, rng: random.Random
) -> int:
    """Select random action with prob epsilon, else greedy argmax (random tie-break)."""
    if rng.random() < epsilon:
        return rng.randrange(len(q_table[state]))
    q_vals = q_table[state]
    max_q = max(q_vals)
    best_actions = [a for a, q in enumerate(q_vals) if q == max_q]
    return rng.choice(best_actions)


def train_sarsa(
    env: CliffWalkingEnv,
    episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 1.0,
    epsilon: float = 0.1,
    seed: int = 42,
) -> Tuple[List[List[float]], List[float]]:
    """On-policy SARSA: updates Q(s, a) toward r + gamma * Q(s', a')."""
    rng = random.Random(seed)
    q = [[0.0] * env.num_actions for _ in range(env.num_states)]
    returns: List[float] = []

    for _ in range(episodes):
        s = env.reset()
        a = epsilon_greedy(q, s, epsilon, rng)
        ep_return = 0.0
        for _step in range(1000):
            s_next, r, done = env.step(a)
            ep_return += r
            a_next = epsilon_greedy(q, s_next, epsilon, rng)
            target = r if done else r + gamma * q[s_next][a_next]
            q[s][a] += alpha * (target - q[s][a])
            s, a = s_next, a_next
            if done:
                break
        returns.append(ep_return)
    return q, returns


def train_q_learning(
    env: CliffWalkingEnv,
    episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 1.0,
    epsilon: float = 0.1,
    seed: int = 42,
) -> Tuple[List[List[float]], List[float]]:
    """Off-policy Q-Learning: updates Q(s, a) toward r + gamma * max_a' Q(s', a')."""
    rng = random.Random(seed)
    q = [[0.0] * env.num_actions for _ in range(env.num_states)]
    returns: List[float] = []

    for _ in range(episodes):
        s = env.reset()
        ep_return = 0.0
        for _step in range(1000):
            a = epsilon_greedy(q, s, epsilon, rng)
            s_next, r, done = env.step(a)
            ep_return += r
            target = r if done else r + gamma * max(q[s_next])
            q[s][a] += alpha * (target - q[s][a])
            s = s_next
            if done:
                break
        returns.append(ep_return)
    return q, returns


def greedy_rollout(env: CliffWalkingEnv, q_table: List[List[float]]) -> List[Tuple[int, int]]:
    """Roll out the deterministic greedy policy (epsilon=0) from start to goal."""
    s = env.reset()
    path = [env.idx_to_state(s)]
    for _ in range(100):
        best_a = max(range(env.num_actions), key=lambda a: q_table[s][a])
        s, _, done = env.step(best_a)
        path.append(env.idx_to_state(s))
        if done:
            break
    return path


def render_path(env: CliffWalkingEnv, path: List[Tuple[int, int]]) -> str:
    path_set = set(path)
    lines = []
    for r in range(env.rows):
        row_chars = []
        for c in range(env.cols):
            pos = (r, c)
            if pos == env.start:
                row_chars.append("S")
            elif pos == env.goal:
                row_chars.append("G")
            elif pos in env.cliff:
                row_chars.append("C")
            elif pos in path_set:
                row_chars.append("*")
            else:
                row_chars.append(".")
        lines.append(" ".join(row_chars))
    return "\n".join(lines)


def main() -> None:
    env = CliffWalkingEnv()
    q_sarsa, ret_sarsa = train_sarsa(env, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1)
    q_ql, ret_ql = train_q_learning(env, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1)

    sarsa_avg = sum(ret_sarsa[-100:]) / 100.0
    ql_avg = sum(ret_ql[-100:]) / 100.0
    sarsa_path = greedy_rollout(env, q_sarsa)
    ql_path = greedy_rollout(env, q_ql)

    print(f"SARSA      last-100 avg training return: {sarsa_avg:6.2f} | greedy path len: {len(sarsa_path) - 1}")
    print(f"Q-Learning last-100 avg training return: {ql_avg:6.2f} | greedy path len: {len(ql_path) - 1}")
    print("\nSARSA Greedy Path (safe upper route):")
    print(render_path(env, sarsa_path))
    print("\nQ-Learning Greedy Path (optimal cliff-edge route):")
    print(render_path(env, ql_path))


if __name__ == "__main__":
    main()
