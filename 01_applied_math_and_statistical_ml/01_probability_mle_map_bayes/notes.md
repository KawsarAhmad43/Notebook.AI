# 01.01 — Distributions, MLE vs MAP & Bayesian Updating

## First-Principles Intuition
Loss functions are not arbitrary formulas: MSE is Gaussian MLE, Cross-Entropy is Categorical MLE, and L2 weight decay is a Gaussian MAP prior.

## Core Internals
- Gaussian, Bernoulli, Categorical, Dirichlet, and Log-Normal tails in ML.
- Maximum Likelihood Estimation (MLE) -> negative log-likelihood loss.
- Maximum A Posteriori (MAP) -> prior p(w) producing L2 (Gaussian) and L1 (Laplace) regularization.
- Bayesian uncertainty vs point estimates; variance propagation.

## Key Equations & Mental Checks
- `theta_MLE = argmax sum log p(x_i|theta)`
- `theta_MAP = argmax [sum log p(x_i|theta) + log p(theta)]`

## Industry Context
DeepMind and quant interviews frequently ask you to derive MSE or BCE directly from MLE.

## Common Interview Traps
- Confusing likelihood P(X|theta) with posterior P(theta|X) when prior imbalance exists.

## Implementation Targets
- MLE vs MAP coin/regression demo showing L2 shrinkage as a Gaussian prior.

## Exercises
- Ex 01.1.1: Derive and implement Gaussian MLE vs MAP (Gaussian & Laplace priors) and compare coefficient shrinkage.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
