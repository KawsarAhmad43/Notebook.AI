# 09.04 — Continuous Control (SAC) & Multi-Agent RL (MARL)

## First-Principles Intuition
Physical actuators need smooth continuous off-policy control; multi-agent worlds introduce non-stationarity.

## Core Internals
- Soft Actor-Critic (SAC): maximum-entropy RL, twin clipped Q-critics, automatic alpha tuning.
- MARL: non-stationarity, CTDE (Centralized Training, Decentralized Execution), credit assignment (QMIX/MAPPO).

## Key Equations & Mental Checks
- `J(pi) = sum E[r(s_t, a_t) + alpha * H(pi(.|s_t))]`

## Industry Context
Standard choice for real-world robot manipulation and multi-agent simulation.

## Common Interview Traps
- Ignoring non-stationarity when multiple agents learn simultaneously in independent Q-learning.

## Implementation Targets
- SAC continuous control implementation on Pendulum-v1 (or MARL 2-agent grid).

## Exercises
- Ex 09.4.1: Implement twin-Q SAC or a 2-agent cooperative MARL environment.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
