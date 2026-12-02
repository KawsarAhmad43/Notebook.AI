# 02.03 — Missingness (MCAR/MAR/MNAR), Outliers & Extreme Imbalance

## First-Principles Intuition
Mean imputation destroys variance and MNAR signal; naive SMOTE leaks and ruins probability calibration.

## Core Internals
- MCAR, MAR, MNAR mechanisms and missingness indicator flags.
- Robust scaling (IQR, QuantileTransformer) vs StandardScaler under heavy tails.
- Class weights (scale_pos_weight), focal adjustments, and cost-optimal decision thresholds.

## Key Equations & Mental Checks
- `Optimal threshold p* = C_FP / (C_FP + C_FN)`

## Industry Context
Fraud, ads CTR, anomaly detection, and medical screening operate at 0.01%-2% positive rates.

## Common Interview Traps
- Applying SMOTE before K-Fold splitting, generating synthetic duplicates across train/val.

## Implementation Targets
- Imbalanced benchmark comparing SMOTE-inside-CV vs class weighting + business-cost threshold tuning.

## Exercises
- Ex 02.3.1: Evaluate naive vs leak-free imbalance handling on a 1:200 fraud dataset optimizing PR-AUC and net cost.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
