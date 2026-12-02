# 15.04 — Production Serving, Feature Stores, Caching, Routing & Drift Ops

## First-Principles Intuition
Shipping a model is day 1; keeping latency low, GPU spend optimized, and detecting silent decay is day 2 through year 5.

## Core Internals
- Online/Offline Feature Stores preventing train-serve skew.
- LLM Production patterns: Semantic Caching, Small-to-Large Cascade Routing, Async FastAPI streaming.
- Shadow & Canary rollouts.
- Data Drift (PSI, KS-test, Wasserstein) vs Concept Drift (P(Y|X) shifts).

## Key Equations & Mental Checks
- `PSI = sum (Actual% - Expected%) * ln(Actual% / Expected%)`

## Industry Context
Standard Staff/Senior MLOps and Applied ML production expectation.

## Common Interview Traps
- Assuming zero data drift means zero concept drift when external user intent shifts.

## Implementation Targets
- Dockerized async FastAPI service (P50/P95/P99 histograms) + PSI/KS drift monitor.

## Exercises
- Ex 15.4.1: Ship a Dockerized async FastAPI service with latency percentiles and a PSI/KS drift detector.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
