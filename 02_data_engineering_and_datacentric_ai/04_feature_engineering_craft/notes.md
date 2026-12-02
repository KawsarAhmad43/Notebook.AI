# 02.04 — OOF Target Encoding, Point-in-Time ASOF Joins & Temporal Features

## First-Principles Intuition
Raw IDs and timestamps need point-in-time historical statistics and smoothed encodings to unlock strong tabular performance.

## Core Internals
- High-cardinality categoricals: frequency encoding vs Out-of-Fold (OOF) smoothed target encoding.
- Empirical Bayes smoothing (n*mean + m*prior)/(n+m).
- Point-in-time ASOF joins preventing future peeks.
- Cyclical sin/cos encoding for periodic time.

## Key Equations & Mental Checks
- `enc(c) = (n_c * y_bar_c + m * y_bar_global) / (n_c + m)`

## Industry Context
Clean point-in-time features often beat complex deep models on structured enterprise problems.

## Common Interview Traps
- Computing target encoding on all training rows at once (causes severe target leakage).

## Implementation Targets
- From-scratch sklearn-compatible OOF Smoothed Target Encoder.

## Exercises
- Ex 02.4.1: Implement OOF Smoothed Target Encoding in Python and prove rare categories do not overfit.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
