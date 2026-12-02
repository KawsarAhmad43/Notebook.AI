# 02.05 — Web-Scale Curation, MinHash Dedup & Active Learning

## First-Principles Intuition
Data quality beats architecture tweaks: FineWeb/Llama-3 gains came heavily from aggressive deduplication, filtering, and data mixtures.

## Core Internals
- CommonCrawl extraction, heuristic quality filters, perplexity filtering, and PII scrubbing.
- MinHash + Locality-Sensitive Hashing (LSH) for near-duplicate removal at billion-doc scale.
- Data Flywheels & Active Learning: uncertainty sampling, entropy, and core-set diversity for labeling budgets.

## Key Equations & Mental Checks
- `Jaccard(A,B) ~ P(min_hash(A) == min_hash(B))`

## Industry Context
Every frontier LLM and robotics team runs dedicated Data-Centric pipelines.

## Common Interview Traps
- Training on deduplication-skipped corpora causing memorization and inflated benchmark scores.

## Implementation Targets
- From-scratch MinHash LSH near-duplicate detector + Active Learning uncertainty sampler.

## Exercises
- Ex 02.5.1: Build a MinHash LSH deduplicator over 10k noisy text documents and remove >85% Jaccard duplicates.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
