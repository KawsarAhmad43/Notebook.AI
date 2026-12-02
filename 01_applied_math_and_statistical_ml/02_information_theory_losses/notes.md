# 01.02 — Entropy, Cross-Entropy, KL/JSD & Mutual Information

## First-Principles Intuition
Every generative model, classifier, VAE, distillation pipeline, and RLHF KL-penalty optimizes information-theoretic divergences.

## Core Internals
- Shannon Entropy H(P) as minimum expected bits.
- Cross-Entropy H(P,Q) = H(P) + KL(P||Q).
- Forward KL (KL(P||Q) -> mode-covering, blurry) vs Reverse KL (KL(Q||P) -> mode-seeking, sharp).
- Jensen-Shannon Divergence (symmetric) and Mutual Information I(X;Y) (InfoNCE lower bound).

## Key Equations & Mental Checks
- `KL(P||Q) = sum P(x) log(P(x)/Q(x))`
- `H(P,Q) = -sum P(x) log Q(x)`

## Industry Context
Forward vs Reverse KL explains why VAEs blur, GANs drop modes, and RLHF prevents policy collapse.

## Common Interview Traps
- Forgetting KL(P||Q) != KL(Q||P) when choosing distillation or RL regularization directions.

## Implementation Targets
- Interactive PyTorch script fitting a unimodal Gaussian Q to a bimodal P under Forward KL vs Reverse KL.

## Exercises
- Ex 01.2.1: Optimize Q=N(mu, sigma) to fit a bimodal mixture P under Forward KL vs Reverse KL and plot both fits.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
