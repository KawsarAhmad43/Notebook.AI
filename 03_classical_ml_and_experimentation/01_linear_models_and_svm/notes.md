# 03.01 — Linear/Logistic Regression (From Scratch), L1/L2 & SVMs

## First-Principles Intuition
Linear models are convex, fast, calibrated baselines; SVMs introduce maximum-margin geometry and the Kernel Trick.

## Core Internals
- Normal Equation vs GD; log-sum-exp numerical stability for Softmax/BCE.
- L1 (sparse diamond geometry) vs L2 (proportional shrinkage).
- SVM hinge loss, soft margin C, and RBF kernel dual intuition.

## Key Equations & Mental Checks
- `grad_w = (1/N) X^T (sigmoid(Xw) - y) + lambda w`

## Industry Context
Baseline workhorse in ad CTR, credit scoring, and high-dimensional sparse text.

## Common Interview Traps
- Forgetting feature scaling before regularized regression or RBF SVMs.

## Implementation Targets
- From-scratch NumPy Linear and Multiclass Logistic Regression with L1/L2 and early stopping.

## Exercises
- Ex 03.1.1: Implement Logistic Regression in NumPy and verify gradients with finite differences.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
