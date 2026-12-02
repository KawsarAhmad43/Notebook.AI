# 09.01 — MDPs, Bellman Equations & SARSA vs Q-Learning

## First-Principles Intuition
RL learns sequential control from delayed scalar rewards rather than static i.i.d. labels.

## Core Internals
- MDP tuple (S, A, P, R, gamma), Return G_t, V(s), Q(s,a).
- Bellman Expectation and Optimality equations.
- Monte Carlo vs TD(0) bootstrapping; SARSA (on-policy) vs Q-Learning (off-policy).

## Key Equations & Mental Checks
- `Q(s,a) <- Q(s,a) + alpha * [r + gamma max_a' Q(s',a') - Q(s,a)]`

## Industry Context
Foundation for robotics, bidding, routing, games, and LLM post-training.

## Common Interview Traps
- Confusing on-policy safety (SARSA) with off-policy optimal path (Q-Learning) under epsilon exploration.

## Implementation Targets
- From-scratch GridWorld / CliffWalking SARSA vs Q-Learning comparison.

## Exercises
- Ex 09.1.1: Implement SARSA and Q-Learning on CliffWalking and plot safe vs optimal trajectories.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
