# 11.02 — Hybrid Search (BM25+Dense+RRF), ColBERT, Rerankers & HyDE

## First-Principles Intuition
Pure semantic search misses exact IDs and acronyms; combining BM25 + Dense via RRF and reranking top candidates fixes both.

## Core Internals
- Semantic/structural chunking, Parent-Document (small-to-big) retrieval.
- Reciprocal Rank Fusion (RRF) rank merging.
- Two-stage retrieval: Bi-Encoder top-50 -> Cross-Encoder / ColBERT MaxSim late interaction top-5.
- Query rewriting, Decomposition, and HyDE.

## Key Equations & Mental Checks
- `RRF(d) = sum_{r in rankers} 1 / (60 + rank_r(d))`

## Industry Context
Highest-ROI upgrade for enterprise RAG accuracy.

## Common Interview Traps
- Averaging raw BM25 scores (unbounded) directly with Cosine scores ([0,1]) without RRF.

## Implementation Targets
- From-scratch Hybrid BM25 + Dense + RRF retriever + Cross-Encoder reranker.

## Exercises
- Ex 11.2.1: Prove on a technical-code dataset that Hybrid+RRF+Rerank beats pure dense retrieval on Recall@5 and MRR.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
