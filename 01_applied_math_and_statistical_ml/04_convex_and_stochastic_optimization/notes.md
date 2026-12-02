# 01.04 — Optimization Dynamics, Lagrange Duals & Bayesian HPO (TPE)

## First-Principles Intuition
Understanding convex duality (SVMs/constraints), saddle points, and smart hyperparameter search beats blind grid search by 20x compute.

## Core Internals
- Convex vs non-convex landscapes (local minima vs exponential saddle points in high dimensions).
- Lagrangian multipliers and KKT intuition for constrained optimization.
- Grid/Random vs Bayesian HPO (Tree-structured Parzen Estimators / Optuna) and Hyperband/ASHA early stopping.

## Key Equations & Mental Checks
- `L(x, lambda) = f(x) + sum lambda_i g_i(x)`

## Industry Context
Teams use ASHA/Optuna for tabular & RL tuning and scaling laws + muP for large models.

## Common Interview Traps
- Running full grid search over 8 hyperparameters instead of random/TPE search with pruning.

## Implementation Targets
- From-scratch 2D saddle-point vs ill-conditioned ravine optimizer visualizer + Optuna TPE tuning script.

## Exercises
- Ex 01.4.1: Benchmark Random Search vs TPE (Optuna) with MedianPruner on a multi-hyperparameter objective.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
