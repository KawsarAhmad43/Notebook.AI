# 03.04 — CV Strategies, Metrics (ROC vs PR-AUC) & Calibration

## First-Principles Intuition
Wrong CV splits or uncalibrated probabilities destroy real-world ROI even when offline AUC looks good.

## Core Internals
- StratifiedKFold vs GroupKFold vs Purged/Embargoed TimeSeriesSplit.
- ROC-AUC (rank invariant) vs PR-AUC (sensitive to positive prevalence) vs Log-Loss.
- Probability Calibration: Platt Scaling vs Isotonic Regression + Reliability Diagrams.

## Key Equations & Mental Checks
- `ECE = sum (|B_m|/N) |acc(B_m) - conf(B_m)|`

## Industry Context
Ad bidding and credit pricing require true calibrated probabilities, not just rank ordering.

## Common Interview Traps
- Quoting 99% ROC-AUC on a 0.1% fraud dataset while precision at 80% recall is only 3%.

## Implementation Targets
- Calibration reliability plot + Platt/Isotonic calibration wrapper over LightGBM.

## Exercises
- Ex 03.4.1: Benchmark LR, RF, XGBoost, and LightGBM with GroupKFold, Optuna tuning, and ECE calibration metrics.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
