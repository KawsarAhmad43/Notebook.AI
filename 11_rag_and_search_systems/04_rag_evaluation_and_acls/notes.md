# 11.04 — RAG Evaluation (Recall/Faithfulness), ACLs & Freshness Pipelines

## First-Principles Intuition
Production enterprise RAG must respect per-user document permissions (ACLs), stay fresh on edits, and measure Retriever vs Generator errors separately.

## Core Internals
- Retriever metrics (Recall@K, MRR, NDCG, Context Precision) vs Generator metrics (Faithfulness, Answer Relevance).
- Document-level ACLs / RBAC metadata pre-filtering (never post-filter after top-k!).
- Incremental indexing, content hashing, and deletion sync.

## Key Equations & Mental Checks
- `Precision_ctx = relevant_retrieved / total_retrieved`

## Industry Context
Post-filtering ACLs leaks existence or returns 0 results; enterprise security teams require pre-filtered ACL enforcement.

## Common Interview Traps
- Filtering top-5 retrieved chunks by user permissions AFTER vector search, returning empty context.

## Implementation Targets
- 25-question golden RAG eval harness + ACL-pre-filtered retriever.

## Exercises
- Ex 11.4.1: Build a 25-question golden RAG eval suite measuring Recall@5 and claim-level Faithfulness before/after reranking.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
