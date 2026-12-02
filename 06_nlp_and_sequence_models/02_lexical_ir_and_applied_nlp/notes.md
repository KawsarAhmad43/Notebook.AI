# 06.02 — Lexical IR (BM25), Word2Vec & Applied NLP

## First-Principles Intuition
Dense embeddings miss exact codes and rare entities; BM25 lexical scoring pairs with embeddings to form modern search baselines.

## Core Internals
- TF-IDF vs BM25 (k1 saturation and b length normalization).
- Word2Vec Skip-gram with Negative Sampling.
- Applied NLP: NER (BIO tagging), Information Extraction, Bi-Encoder vs Cross-Encoder accuracy/speed trade-off.

## Key Equations & Mental Checks
- `BM25(q,d) = sum IDF * tf*(k1+1)/(tf + k1*(1 - b + b*|d|/avgdl))`

## Industry Context
BM25 + Bi-Encoder + Cross-Encoder is the backbone of production search and RAG.

## Common Interview Traps
- Using a slow Cross-Encoder across 1M docs instead of two-stage retrieval.

## Implementation Targets
- From-scratch BM25 retriever benchmarked against a Bi-Encoder.

## Exercises
- Ex 06.2.1: Implement BM25 from scratch and compare exact-code vs semantic recall against a dense Bi-Encoder.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
