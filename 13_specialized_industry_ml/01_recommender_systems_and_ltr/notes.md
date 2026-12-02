# 13.01 — Recommender Systems, Two-Tower Retrieval & Search Ranking

## First-Principles Intuition
YouTube, TikTok, Meta, and Amazon serve billions of personalized items under 50ms via multi-stage retrieval and ranking.

## Core Internals
- 4-stage funnel: Candidate Generation -> Pre-Ranking -> Heavy Ranking -> Re-Ranking.
- Collaborative Filtering, ALS, BPR implicit feedback loss.
- Two-Tower Neural Retrieval (in-batch negatives + ANN) vs DLRM/DeepFM feature interactions.
- Learning-to-Rank (Pointwise/Pairwise/Listwise), NDCG@K, Cold-Start, Position Bias.

## Key Equations & Mental Checks
- `NDCG@K = DCG@K / IDCG@K`

## Industry Context
Top interview pillar for Senior Applied ML roles at Big Tech.

## Common Interview Traps
- Neglecting selection/position bias when training click rankers on logged feed data.

## Implementation Targets
- PyTorch Two-Tower recommender with in-batch negatives evaluated on Recall@10 & NDCG@10.

## Exercises
- Ex 13.1.1: Build a Two-Tower retrieval model on MovieLens and evaluate Recall@10 and NDCG@10.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
