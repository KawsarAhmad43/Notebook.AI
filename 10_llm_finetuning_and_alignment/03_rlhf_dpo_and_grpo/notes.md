# 10.03 — RLHF (PPO), DPO/ORPO & Verifiable Reasoning RL (GRPO)

## First-Principles Intuition
SFT imitates; preference RL and verifiable outcome RL (RLVR) teach models what NOT to say and how to reason step-by-step.

## Core Internals
- RLHF: Bradley-Terry Reward Model + PPO + Frozen Ref Model KL penalty.
- DPO: closed-form reward elimination from policy/ref log-ratios; SimPO / ORPO.
- GRPO (DeepSeek-R1): sampling G rollouts per prompt, verifiable correctness rewards, group-normalized advantage (zero Critic model).

## Key Equations & Mental Checks
- `A_i = (R_i - mean(R_1..G)) / (std(R_1..G) + eps)`

## Industry Context
Core post-training stack behind ChatGPT, Claude, Gemini, and thinking/reasoning models.

## Common Interview Traps
- Running DPO or PPO without a KL constraint, causing reward hacking and degenerate gibberish.

## Implementation Targets
- Pure PyTorch DPO loss and GRPO group-advantage loss with KL penalty.

## Exercises
- Ex 10.3.1: Implement dpo_loss and grpo_loss in pure PyTorch and verify gradient directions on chosen/rejected samples.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
