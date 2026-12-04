# 11.02 — Hybrid Search (BM25+Dense+RRF), ColBERT, Rerankers & HyDE

## 1. What You Will Learn & Real ML Problem

Suppose you deploy a RAG assistant for SREs and backend engineers. A developer asks:
> *"How do I fix `ERR_CONN_RESET_0x4F` in the payment gateway?"*

Your pure semantic dense retriever (even a strong one) embeds `"ERR_CONN_RESET_0x4F"` into a `1536`-dim vector. Because that hex code rarely appeared in the embedding model's pretraining data, the model treats it as generic noise and focuses on `"payment gateway"`. It returns `runbook_net_02` (*"General network connection timeouts..."*) instead of `runbook_net_01` (*"When the payment gateway throws `ERR_CONN_RESET_0x4F`..."*).

Meanwhile, pure keyword search (BM25) nails `ERR_CONN_RESET_0x4F`, but fails completely when a user asks *"Why are containers dying from memory pressure?"* while the runbook says *"Pod CrashLoopBackOff with ExitCode_137 means the Linux OOM killer terminated the container."*

In this lesson, you will build the highest-ROI upgrade in enterprise RAG:
1. **Parent-Document (Small-to-Big) chunking** so retrieval is sharp while LLM context stays intact.
2. **Hybrid Search (BM25 + Dense) merged with Reciprocal Rank Fusion (RRF)**.
3. **Two-stage Reranking** using **Cross-Encoders** and **ColBERT MaxSim** late interaction.
4. **HyDE & Query Decomposition** for terse or multi-part queries.

---

## 2. Watch It Break (Minimal Example)

The most common bug when combining BM25 and Dense search is **averaging raw scores directly**:

```python
# BROKEN: Raw BM25 is unbounded [0, 40+]; Cosine similarity is bounded [0, 1]!
bm25_scores  = {"doc_exact_code": 18.4, "doc_semantic": 1.2}
dense_scores = {"doc_exact_code": 0.41, "doc_semantic": 0.89}

# Naive weighted sum: 0.5 * BM25 + 0.5 * Cosine
naive = {d: 0.5 * bm25_scores[d] + 0.5 * dense_scores[d] for d in bm25_scores}
print(naive)  # {'doc_exact_code': 9.405, 'doc_semantic': 1.045}
```

**Why it breaks:**
Because BM25 scores are unbounded (`18.4` vs `1.2`) and Cosine scores live in `[-1, 1]`, BM25 completely drowns out the dense score—your "50/50 hybrid" silently becomes 95% BM25. Even min-max normalization breaks when a query has only 1 or 2 results (the top score becomes `1.0` and the bottom becomes `0.0` regardless of actual relevance). **Reciprocal Rank Fusion (RRF)** solves this by throwing away raw scores and fusing **ranks** instead.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Parent-Document (Small-to-Big) Chunking

Small chunks (`~128` tokens) embed cleanly because they contain one focused idea, whereas large chunks (`~512–1024` tokens) dilute the embedding vector across multiple topics. Yet LLMs need the surrounding paragraph to answer accurately.

**Solution:** Index **child chunks** (`24–128` words) in the vector/BM25 index, store a `parent_id` pointer on each child, and pass the **parent window** (`80–512` words) to the LLM after retrieval.

### B. Hybrid Retrieval + Reciprocal Rank Fusion (RRF)

Run two independent Stage-1 retrievers in parallel:
1. **BM25 (Sparse):** Exact lexical match weighted by inverse document frequency (rare codes like `SQLSTATE_40P01` get huge IDF).
2. **Dense Bi-Encoder:** Encodes `query` and `doc` separately into fixed vectors `(D,)` and compares via cosine similarity.

Merge their ranked lists using **RRF**:
`RRF(d) = sum_{r in rankers} 1 / (60 + rank_r(d))`

Concrete example (`k = 60`, 1-indexed ranks):
- `doc_A` is Rank 1 in BM25 and Rank 4 in Dense:
  `RRF(doc_A) = 1/(60+1) + 1/(60+4) = 0.01639 + 0.01563 = 0.03202`
- `doc_B` is Rank 2 in BM25 and Rank 2 in Dense:
  `RRF(doc_B) = 1/(60+2) + 1/(60+2) = 0.01613 + 0.01613 = 0.03226` (wins slightly!)
- Notice `k = 60` dampens outliers so a single rank-1 hit doesn't dominate a doc ranked #2 by both retrievers.

### C. Two-Stage Retrieval: Bi-Encoder vs Cross-Encoder vs ColBERT

```
Query ──┬──> BM25 (top-50)  ──┐
        └──> Dense (top-50) ──┴──> RRF Merge (top-20) ──> Cross-Encoder / ColBERT ──> Top-5 to LLM
```

Why not run a Cross-Encoder on all 10M docs?
- **Bi-Encoder:** Encodes `doc` offline into **1 vector** `(D,)`. Query time = 1 vector dot product. Fast (`O(1)` per doc), but compresses an entire paragraph into one vector—losing fine-grained token-to-token interactions.
- **Cross-Encoder:** Feeds `[CLS] query [SEP] doc [SEP]` jointly into a Transformer. Every query token attends to every doc token. Super accurate, but `O(N)` Transformer forward passes at query time—too slow for more than `~20–100` candidates.
- **ColBERT (Late Interaction / MaxSim):** The sweet spot. Precomputes **one vector per token** for every doc offline: shape `(N_doc_tokens, D)`. At query time, embeds the query into `(N_q_tokens, D)` and computes:
  `Score(q, d) = sum_{i in q_toks} max_{j in d_toks} <q_i, d_j>`
  Each query token finds its single best-matching document token (`max`), and those maxima are summed across the query. It preserves token-level precision while remaining pre-indexable!

### D. HyDE & Query Decomposition

- **HyDE (Hypothetical Document Embeddings):** User queries are short questions (*"Why did pod die with 137?"*), while docs are declarative answers (*"ExitCode 137 means OOM killer..."*). HyDE prompts a fast LLM to write a fake 3-sentence answer first, embeds that *hypothetical answer*, and searches the index with it.
- **Query Decomposition:** Splits multi-hop questions (*"Compare Q3 revenue of Acme vs Globex"*) into two sub-queries run independently before merging context.

---

## 4. Code Walkthrough

1. **`implementations/hybrid_rag_scratch.py`**
   - `build_parent_child_chunks()`: Slices each document into overlapping child chunks linked to larger parent windows via `parent_id`.
   - `BM25Retriever`: Computes smoothed IDF `log((N - df + 0.5)/(df + 0.5) + 1)` and Okapi BM25 term saturation (`k1=1.5, b=0.75`).
   - `DenseBiEncoderRetriever`: Simulates semantic concept embeddings + character 3-gram smoothing (capturing paraphrases while blurring rare hex codes).
   - `reciprocal_rank_fusion()`: Implements `1 / (60 + rank_1)` across any number of rankers.
   - `colbert_maxsim()`: Exact `sum_i max_j <q_i, d_j>` over token embedding matrices.
   - `CrossEncoderReranker`: Scores `(query, doc)` pairs jointly using exact token coverage, bigram proximity, and semantic alignment.

2. **`implementations/production_hybrid_pipeline.py`**
   - Runs Dense-only, BM25-only, Hybrid+RRF, and Hybrid+RRF+Cross-Encoder Reranker on an 8-runbook SRE dataset with error codes (`ERR_CONN_RESET_0x4F`, `SQLSTATE_40P01`, `ExitCode_137`, `CVE-2024-3094`) and prints `Recall@5` and `MRR@5`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Practical Rules of Thumb
- **Default Enterprise Stack:** BM25 + Dense Bi-Encoder -> RRF (`k=60`, top-50) -> Cross-Encoder Reranker (top-5) -> Parent-Document expansion. Expect a `+10% to +25%` jump in Recall@5 over dense-only.
- **ColBERT Storage Cost:** Storing per-token vectors (`~150` tokens/chunk x `128` dims) takes `10x–30x` more RAM/disk than a single bi-encoder vector, so use binary/2-bit quantization (PLAID) if deploying ColBERT at scale.

### Common Interview Traps
1. **Averaging raw BM25 and Cosine scores:** Uncalibrated scales break retrieval. Always use RRF or a learned linear combiner on calibrated/normalized distributions.
2. **Using HyDE on exact-ID queries:** If a user searches for `"CVE-2024-3094"`, an LLM hallucinating a hypothetical document might invent wrong details. Only route semantic/conceptual queries through HyDE, and keep exact IDs in BM25!
3. **Reranking too few or too many candidates:** Reranking top-5 cannot recover a doc ranked #18 by Stage 1; reranking top-500 blows your latency budget (`>500ms`). Sweet spot is `top-25` to `top-50`.

### Practice Plan
```powershell
python 11_rag_and_search_systems/02_hybrid_rag_colbert_reranking/implementations/hybrid_rag_scratch.py
python 11_rag_and_search_systems/02_hybrid_rag_colbert_reranking/implementations/production_hybrid_pipeline.py
# Complete TODOs in exercises/ex_01_hybrid_rrf_rerank.py, then verify:
python 11_rag_and_search_systems/02_hybrid_rag_colbert_reranking/exercises/verify_ex_01.py
```
