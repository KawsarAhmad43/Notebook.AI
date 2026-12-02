# 02.02 — Data Leakage Forensics (Preprocessing, Temporal, Group, Proxy)

## First-Principles Intuition
A 99% offline score that collapses to 52% in production almost always traces to target or future leakage.

## Core Internals
- Preprocessing leakage: scaling/imputing/TF-IDF before splitting.
- Temporal leakage: future aggregates or unaligned timestamps.
- Group leakage: shared users/patients/devices across train and test.
- Proxy-target leakage: post-outcome columns (e.g., refund_issued for fraud).

## Key Equations & Mental Checks
- `Strict causal invariant: features(t) depend only on events <= t`

## Industry Context
Catching hidden leakage in code review is a hallmark of senior ML engineers.

## Common Interview Traps
- Fitting global statistics or word embeddings on the entire dataset before CV.

## Implementation Targets
- Leak-free sklearn ColumnTransformer + Pipeline architecture.

## Exercises
- Ex 02.2.1: Audit a provided '99% AUC' fraud script with 4 hidden leaks, isolate each root cause, and fix it.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
