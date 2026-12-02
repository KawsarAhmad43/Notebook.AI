# 09.03 — Policy Gradients (REINFORCE), GAE, Actor-Critic & PPO

## First-Principles Intuition
Continuous actions and 128k-token LLM vocabularies require directly optimizing parameterized policies pi(a|s).

## Core Internals
- REINFORCE log-derivative trick + baseline variance reduction.
- Generalized Advantage Estimation (GAE) blending TD bias and MC variance.
- PPO clipped surrogate objective + value loss + entropy bonus.

## Key Equations & Mental Checks
- `L_CLIP = min(r_t(theta) A_t, clip(r_t(theta), 1-eps, 1+eps) A_t)`

## Industry Context
Workhorse behind robotics locomotion, game AI, and RLHF.

## Common Interview Traps
- Forgetting advantage normalization per minibatch, destabilizing policy updates.

## Implementation Targets
- From-scratch ~150-line PyTorch PPO + GAE agent solving CartPole/LunarLander.

## Exercises
- Ex 09.3.1: Implement PPO + GAE from scratch in PyTorch and verify reward + entropy curves.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
