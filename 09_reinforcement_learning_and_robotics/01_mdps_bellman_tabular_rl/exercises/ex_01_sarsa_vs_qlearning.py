"""
Ex 09.1.1: Implement SARSA and Q-Learning on CliffWalking.

Complete the TODOs below, then run:
    python exercises/verify_ex_01.py
"""

import random
from typing import List, Tuple
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "implementations")))
from cliff_walking_rl import CliffWalkingEnv, greedy_rollout  # noqa: E402


def epsilon_greedy_action(
    q_row: List[float], epsilon: float, rng: random.Random
) -> int:
    """
    Choose an action using epsilon-greedy exploration.

    TODO:
      - With probability `epsilon`, return a random action index in [0, len(q_row)).
      - Otherwise, return the greedy action index with the highest Q-value.
        (Tie-break randomly among actions that share the max Q-value.)
    """
    raise NotImplementedError("Implement epsilon_greedy_action")


def td_target_sarsa(
    reward: float,
    q_next_row: List[float],
    next_action: int,
    gamma: float,
    done: bool,
) -> float:
    """
    Compute the on-policy SARSA TD target.

    Hint:
      If `done` is True, there is no future reward, so target = reward.
      Otherwise, target = reward + gamma * q_next_row[next_action].
    """
    raise NotImplementedError("Implement td_target_sarsa")


def td_target_q_learning(
    reward: float,
    q_next_row: List[float],
    gamma: float,
    done: bool,
) -> float:
    """
    Compute the off-policy Q-Learning TD target.

    Hint:
      If `done` is True, target = reward.
      Otherwise, target = reward + gamma * max(q_next_row).
    """
    raise NotImplementedError("Implement td_target_q_learning")


def train_agent(
    env: CliffWalkingEnv,
    mode: str,
    episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 1.0,
    epsilon: float = 0.1,
    seed: int = 42,
) -> Tuple[List[List[float]], List[float]]:
    """
    Train either 'sarsa' or 'q_learning' on CliffWalkingEnv.

    TODO:
      1. Initialize Q-table of zeros: shape (env.num_states, env.num_actions).
      2. For each episode:
         - Reset env to get state `s`.
         - For SARSA, pick initial action `a` before the inner loop.
         - Step up to 1000 times:
           * For Q-Learning, pick `a` at the start of each step.
           * Take `s_next, r, done = env.step(a)` and accumulate `ep_return += r`.
           * Compute `target` using `td_target_sarsa` or `td_target_q_learning`.
             (For SARSA, pick `a_next = epsilon_greedy_action(q[s_next], epsilon, rng)` first.)
           * Update `q[s][a] += alpha * (target - q[s][a])`.
           * Advance `s = s_next` (and `a = a_next` for SARSA).
           * Break if `done`.
      3. Return `(q, episode_returns)`.
    """
    assert mode in ("sarsa", "q_learning"), f"Unknown mode: {mode}"
    raise NotImplementedError("Implement train_agent")
