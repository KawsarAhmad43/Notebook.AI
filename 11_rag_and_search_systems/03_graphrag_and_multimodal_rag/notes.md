# 11.03 — GraphRAG & Multimodal Visual Document Retrieval (ColPali)

## First-Principles Intuition
Chunk RAG fails global synthesis across 1,000 docs and chokes on PDF tables/diagrams; GraphRAG and visual page retrieval solve both.

## Core Internals
- GraphRAG: Entity-Relation extraction -> Leiden community clustering -> hierarchical summaries.
- Multi-hop graph traversal + local vector fusion.
- Multimodal RAG: ColPali / VLM patch-level late interaction directly over PDF page images.

## Key Equations & Mental Checks
- `Score(q, page) = sum_{i in q_toks} max_{j in page_patches} <q_i, p_j>`

## Industry Context
Critical for legal contracts, financial filings, and engineering schematics.

## Common Interview Traps
- Expecting naive OCR text extraction to preserve multi-column financial tables cleanly.

## Implementation Targets
- Mini Entity-Relation GraphRAG builder + multi-hop synthesis test.

## Exercises
- Ex 11.3.1: Build a lightweight Entity-Relation GraphRAG index over linked documents and answer a cross-doc synthesis query.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
