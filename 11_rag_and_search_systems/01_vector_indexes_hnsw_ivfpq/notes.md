# 11.01 — Vector DB Internals: HNSW, IVF-PQ & Quantization

## First-Principles Intuition
Exact brute-force cosine search fails past ~100k vectors. ANN indexes trade <2% recall for millisecond P99 latency.

## Core Internals
- Cosine vs Dot Product vs L2 under L2-normalization.
- HNSW multi-layer proximity graphs (M, efConstruction, efSearch).
- IVF-PQ coarse Voronoi partitioning + Product Quantization + Scalar/Binary (1-bit) compression.

## Key Equations & Mental Checks
- `RAM_PQ = N * M_subspaces * (bits / 8)`

## Industry Context
Vector DB memory & index tuning is a core GenAI production skill.

## Common Interview Traps
- Storing raw 1536-dim float32 vectors in RAM for 100M docs (~614 GB) instead of using PQ/Binary compression.

## Implementation Targets
- FAISS Flat vs HNSW vs IVF-PQ Recall@10 vs latency vs RAM benchmark.

## Exercises
- Ex 11.1.1: Benchmark Flat, HNSW, and IVF-PQ on 100k vectors plotting Recall@10 vs P95 latency.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
