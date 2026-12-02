# 03.02 — CART Decision Trees (From Scratch) & Random Forests

## First-Principles Intuition
Recursive axis-aligned splits learn non-linear interactions without feature scaling; bagging slashes variance.

## Core Internals
- Gini Impurity vs Entropy vs MSE split gain.
- Bias-variance trade-off of deep trees.
- Bagging + feature subsampling (sqrt(p)) decorrelating tree errors in Random Forests.

## Key Equations & Mental Checks
- `Gini = 1 - sum p_k^2`
- `Gain = I_parent - (w_L I_L + w_R I_R)`

## Industry Context
Strong low-tuning baseline and feature-interaction probe.

## Common Interview Traps
- Assuming Random Forest feature impurity importance is unbiased on high-cardinality features.

## Implementation Targets
- From-scratch NumPy CART Classifier and Regressor.

## Exercises
- Ex 03.2.1: Build CART from scratch and match scikit-learn splits on Iris/Breast Cancer.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
