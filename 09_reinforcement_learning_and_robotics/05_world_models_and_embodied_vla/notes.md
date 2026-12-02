# 09.05 — World Models (MCTS/Dreamer) & Embodied Robotics (VLA/Sim-to-Real)

## First-Principles Intuition
Planning inside a learned latent world model and grounding VLMs into robot actions (VLAs) bridges digital AI to the physical world.

## Core Internals
- Model-Based RL: AlphaZero MCTS (PUCT) + Dreamer latent RSSM imagination.
- Imitation Learning: Behavior Cloning (covariate shift/DAgger), Action Chunking (ACT), Diffusion Policy.
- Vision-Language-Action (VLA) models (RT-2/OpenVLA style discrete/continuous action tokens) & Sim-to-Real domain randomization.

## Key Equations & Mental Checks
- `PUCT(s,a) = Q(s,a) + c * P(s,a) * sqrt(sum_b N(s,b)) / (1 + N(s,a))`

## Industry Context
Core research at Google DeepMind Robotics, Physical Intelligence, Tesla Optimus, and Figure.

## Common Interview Traps
- Expecting pure Behavior Cloning to recover when the robot drifts slightly off expert demonstration states.

## Implementation Targets
- MCTS Connect-4 / Tic-Tac-Toe planner + Behavior Cloning vs DAgger toy demo.

## Exercises
- Ex 09.5.1: Implement an MCTS solver with UCB/PUCT rollouts for a deterministic board game.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
