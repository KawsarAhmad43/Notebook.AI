# 09.02 — Deep Q-Networks (DQN), Replay Buffer & Target Networks

## First-Principles Intuition
Function approximation + bootstrapping + off-policy learning forms the Deadly Triad that diverges without stabilization.

## Core Internals
- Deadly Triad instability.
- Experience Replay Buffer + Frozen Target Network.
- Double DQN (decoupling selection/eval), Dueling DQN (V+A), Prioritized Replay.

## Key Equations & Mental Checks
- `y_i = r_i + gamma * Q_target(s'_i, argmax_a Q_online(s'_i, a))`

## Industry Context
Classic Deep RL engineering interview coding exercise.

## Common Interview Traps
- Updating target network weights on every single gradient step instead of periodic/Polyak sync.

## Implementation Targets
- Clean PyTorch DQN + Replay Buffer solving CartPole-v1.

## Exercises
- Ex 09.2.1: Implement DQN with Double-Q target updates and solve CartPole-v1.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
