"""Verification suite for Ex 09.1.1: SARSA vs Q-Learning on CliffWalking."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "implementations")))

from cliff_walking_rl import CliffWalkingEnv, greedy_rollout  # noqa: E402
from ex_01_sarsa_vs_qlearning import (  # noqa: E402
    epsilon_greedy_action,
    td_target_q_learning,
    td_target_sarsa,
    train_agent,
)


def test_epsilon_greedy() -> None:
    rng = random.Random(0)
    q_row = [1.0, 5.0, 2.0, 0.0]
    assert epsilon_greedy_action(q_row, epsilon=0.0, rng=rng) == 1
    counts = [0, 0, 0, 0]
    for _ in range(1000):
        counts[epsilon_greedy_action(q_row, epsilon=1.0, rng=rng)] += 1
    assert all(c > 180 for c in counts), f"Expected uniform random exploration, got {counts}"


def test_td_targets() -> None:
    q_next = [1.0, 10.0, -5.0, 2.0]
    assert abs(td_target_sarsa(-1.0, q_next, next_action=0, gamma=0.9, done=False) - (-0.1)) < 1e-6
    assert abs(td_target_sarsa(-1.0, q_next, next_action=0, gamma=0.9, done=True) - (-1.0)) < 1e-6
    assert abs(td_target_q_learning(-1.0, q_next, gamma=0.9, done=False) - 8.0) < 1e-6
    assert abs(td_target_q_learning(-1.0, q_next, gamma=0.9, done=True) - (-1.0)) < 1e-6


def test_cliff_walking_behavior() -> None:
    env = CliffWalkingEnv()
    q_sarsa, ret_sarsa = train_agent(env, mode="sarsa", episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=42)
    q_ql, ret_ql = train_agent(env, mode="q_learning", episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=42)

    sarsa_avg = sum(ret_sarsa[-100:]) / 100.0
    ql_avg = sum(ret_ql[-100:]) / 100.0
    sarsa_path = greedy_rollout(env, q_sarsa)
    ql_path = greedy_rollout(env, q_ql)

    assert sarsa_avg > ql_avg, f"Expected SARSA ({sarsa_avg:.1f}) > Q-Learning ({ql_avg:.1f}) during training"
    assert len(ql_path) - 1 == 13, f"Expected Q-Learning optimal path length 13, got {len(ql_path) - 1}"
    assert len(sarsa_path) - 1 >= 15, f"Expected SARSA safe path length >= 15, got {len(sarsa_path) - 1}"


if __name__ == "__main__":
    test_epsilon_greedy()
    test_td_targets()
    test_cliff_walking_behavior()
    print("All 09.01 verification tests passed!")
