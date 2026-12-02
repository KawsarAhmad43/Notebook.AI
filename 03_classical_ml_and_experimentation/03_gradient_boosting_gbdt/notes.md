# 03.03 — XGBoost (2nd-Order), LightGBM (GOSS/EFB) & CatBoost

## First-Principles Intuition
GBDTs fit trees sequentially to functional gradients; 2nd-order Taylor approximations and histogram binning dominate tabular ML.

## Core Internals
- Gradient Boosting as functional gradient descent.
- XGBoost: Gradient g_i + Hessian h_i, optimal leaf weight -G/(H+lambda), gamma pruning.
- LightGBM: quantile histograms, GOSS, EFB, leaf-wise growth overfit traps.
- CatBoost: symmetric oblivious trees and ordered target encoding.

## Key Equations & Mental Checks
- `w_leaf* = - sum(g_i) / (sum(h_i) + lambda)`

## Industry Context
80%+ of structured tabular industry models run on LightGBM, XGBoost, or CatBoost.

## Common Interview Traps
- Using LightGBM leaf-wise num_leaves=255 on small datasets without min_child_samples regularization.

## Implementation Targets
- Minimal 60-line GBDT Regressor from scratch + production LightGBM/XGBoost/CatBoost benchmark.

## Exercises
- Ex 03.3.1: Build a minimal GBDT from scratch using custom stumps and plot train/val loss over rounds.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
