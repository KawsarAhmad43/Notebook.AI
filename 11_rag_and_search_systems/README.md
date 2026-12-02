# Phase 11: RAG, Enterprise Search & Knowledge Systems

> Master HNSW & IVF-PQ vector indexes, Hybrid BM25+Dense+RRF, ColBERT/Cross-Encoders, GraphRAG, Multimodal ColPali, ACLs, and RAG evals.

## Topics / Chapters

### [11.01 — Vector DB Internals: HNSW, IVF-PQ & Quantization](./01_vector_indexes_hnsw_ivfpq/index.html)
- **Intuition:** Exact brute-force cosine search fails past ~100k vectors. ANN indexes trade <2% recall for millisecond P99 latency.
- **Industry:** Vector DB memory & index tuning is a core GenAI production skill.
- **Exercises:** 1 tasks in `./01_vector_indexes_hnsw_ivfpq/exercises/`

### [11.02 — Hybrid Search (BM25+Dense+RRF), ColBERT, Rerankers & HyDE](./02_hybrid_rag_colbert_reranking/index.html)
- **Intuition:** Pure semantic search misses exact IDs and acronyms; combining BM25 + Dense via RRF and reranking top candidates fixes both.
- **Industry:** Highest-ROI upgrade for enterprise RAG accuracy.
- **Exercises:** 1 tasks in `./02_hybrid_rag_colbert_reranking/exercises/`

### [11.03 — GraphRAG & Multimodal Visual Document Retrieval (ColPali)](./03_graphrag_and_multimodal_rag/index.html)
- **Intuition:** Chunk RAG fails global synthesis across 1,000 docs and chokes on PDF tables/diagrams; GraphRAG and visual page retrieval solve both.
- **Industry:** Critical for legal contracts, financial filings, and engineering schematics.
- **Exercises:** 1 tasks in `./03_graphrag_and_multimodal_rag/exercises/`

### [11.04 — RAG Evaluation (Recall/Faithfulness), ACLs & Freshness Pipelines](./04_rag_evaluation_and_acls/index.html)
- **Intuition:** Production enterprise RAG must respect per-user document permissions (ACLs), stay fresh on edits, and measure Retriever vs Generator errors separately.
- **Industry:** Post-filtering ACLs leaks existence or returns 0 results; enterprise security teams require pre-filtered ACL enforcement.
- **Exercises:** 1 tasks in `./04_rag_evaluation_and_acls/exercises/`
