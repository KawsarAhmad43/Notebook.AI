# 11.04 — RAG Evaluation (Recall/Faithfulness), ACLs & Freshness Pipelines

## 1. What You Will Learn & Real ML Problem

Shipping an enterprise RAG system introduces three production failures that never show up in a weekend prototype:
1. **Permission Leakage / Empty Results:** An engineer asks *"What is the Q4 bonus plan?"*. The top-3 global vector matches are all restricted `exec`-only compensation docs. If your system filters permissions *after* vector search, it drops all 3 and tells the engineer *"No documents found"*—even though an `eng`-accessible bonus rubric exists at rank #4! Worse, if a naive cache or error message reveals the restricted doc titles, you fail a SOC2 security audit.
2. **Stale & Ghost Documents:** When a Confluence page is edited or an employee's termination policy is deleted, re-indexing the entire 10M-doc corpus nightly wastes thousands of dollars in embedding API calls, while skipping deletions leaves "ghost" chunks answering with deleted policies.
3. **Blaming the Wrong Component:** When a user says *"The RAG bot hallucinated!"*, you cannot fix it until you measure **Retriever** errors (`Recall@K`, `MRR`, `NDCG`, `Context Precision`) separately from **Generator** errors (`Faithfulness`, `Answer Relevance`).

---

## 2. Watch It Break (Minimal Example)

Here is the classic **Post-Filter ACL Bug** in 8 lines:

```python
# Corpus sorted by similarity to "Q4 bonus plan":
global_top_3 = [
    ("exec_bonus_1", {"exec"}, 0.96),
    ("exec_bonus_2", {"exec"}, 0.94),
    ("exec_bonus_3", {"exec"}, 0.91),
]
# Rank #4 was ("eng_bonus_1", {"eng"}, 0.85) — never even fetched!

user_roles = {"eng"}
# BROKEN: Post-filter after top-k=3 returns EMPTY list []!
authorized = [doc for doc, roles, _ in global_top_3 if roles & user_roles]
print("Post-filter result:", authorized)  # []
```

**Why it breaks:**
Top-K selection happened *before* permission checking. Whenever `K` restricted documents outscore the user's authorized documents, the user gets **zero** context, causing the LLM to either refuse or hallucinate.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Document-Level ACLs: Pre-Filtering vs Post-Filtering

```
BROKEN (Post-Filter):
  Query -> Vector Top-K (unfiltered) -> [exec_1, exec_2, exec_3] -> ACL Filter -> [] (Empty!)

SECURE (Pre-Filter):
  Query + User Roles {"eng"} -> ACL Bitmap/Metadata Filter FIRST -> [eng_1, eng_2, ...] -> Vector Top-K -> [eng_1]
```

In production vector DBs (Qdrant, Milvus, Weaviate, pgvector, Pinecone):
1. Store `allowed_roles` / `allowed_users` as indexed payload metadata on every chunk.
2. At query time, pass the user's JWT roles into the **pre-filter** predicate so the ANN index (HNSW/IVF) only evaluates or returns nodes whose ACL bitmap intersects `user_roles`.
3. **Never cache** retrieved answers globally across users—cache keys must include `hash(sorted(user_roles))` or only cache post-ACL results.

### B. Incremental Freshness Pipelines (Content Hashing + Deletion Sync)

Re-embedding unchanged documents burns GPU/API budget. Instead, maintain a lightweight metadata store `{doc_id -> sha256(text + roles)}`:
- **Unchanged hash:** Skip embedding and vector upsert completely (`O(1)` hash check).
- **Changed hash:** Re-chunk, re-embed, and overwrite all chunks for `doc_id`.
- **Missing from source snapshot (or webhook delete):** Tombstone/delete all chunks with `doc_id` from both the vector index and BM25 index.

### C. Separating Retriever vs Generator Evaluation (RAG Triad)

Never evaluate RAG with a single end-to-end "accuracy" score. Split it into two layers:

1. **Retriever Metrics (Did we fetch the right chunks?)**
   - `Recall@K`: Fraction of all ground-truth relevant docs that appear in the top-`K`.
   - `MRR@K` (Mean Reciprocal Rank): `1 / rank_of_first_relevant_doc`. Rewards pushing the answer to Rank #1.
   - `NDCG@K`: Rewards placing relevant docs higher using logarithmic discount `1 / log2(rank + 1)`.
   - `Context Precision`: `Precision_ctx = relevant_retrieved / total_retrieved`. Measures signal-to-noise ratio in the LLM's context window.

2. **Generator Metrics (Did the LLM obey the fetched chunks?)**
   - **Claim-Level Faithfulness:** Decompose the LLM's answer into atomic claims (e.g., `"service_5 uses port_8005"`). Check what fraction of claims are **entailed** by the retrieved context. If `Recall@5 = 1.0` but `Faithfulness = 0.4`, your **prompt/LLM** is hallucinating. If `Recall@5 = 0.6` and `Faithfulness = 0.9`, your **retriever** is the bottleneck!
   - **Answer Relevance:** Does the generated answer actually address the user's question (vs dodging it)?

---

## 4. Code Walkthrough

1. **`implementations/acl_freshness_retriever.py`**
   - `SecureFreshRetriever.sync_corpus()`: Computes SHA-256 over `text + sorted(allowed_roles)`, skips unchanged docs, updates modified docs, and deletes removed `doc_id`s.
   - `broken_post_filter_search()` vs `pre_filtered_search()`: Side-by-side proof showing post-filter returning `[]` for `eng` on `"Q4 bonus plan"` while pre-filter cleanly returns `eng_bonus_1`.

2. **`implementations/rag_eval_harness.py`**
   - `recall_at_k`, `context_precision`, `mrr_at_k`, `ndcg_at_k`: Exact retriever metrics.
   - `claim_faithfulness`, `answer_relevance`: Generator metrics.
   - `build_25_golden_cases()` & `evaluate_suite()`: Evaluates a 25-question golden dataset comparing Baseline Dense vs Hybrid+Reranker across all 6 metrics.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Practical Rules of Thumb
- **Gate CI/CD on a 25–100 Question Golden Set:** Every time you change chunk size, embedding model, prompt, or reranker, run the golden eval suite and block deployment if `Recall@5` or `Faithfulness` regresses.
- **Pre-filter Performance in HNSW:** If a user's ACL filter matches `< 1%` of the corpus, standard HNSW graph traversal can stall or lose recall (because most neighbors fail the filter). Production engines (Qdrant, Vespa) automatically fall back to exact brute-force scan over the `< 1%` filtered subset, which is both faster and 100% accurate!

### Common Interview Traps
1. **Post-filtering ACLs after Top-K:** Returns empty context when restricted docs outrank authorized docs, and can leak existence via side-channels.
2. **Checking only end-to-end answer correctness:** Without `Recall@K` vs `Faithfulness`, you cannot tell whether to fix chunking/retrieval or fix the system prompt.
3. **Forgetting ACL changes in content hashes:** If a doc's text stays identical but its `allowed_roles` changes from `["eng"]` to `["exec"]`, hashing only `text` will skip updating the ACL metadata in the vector DB—leaving a security hole! Always hash `text + roles`.

### Practice Plan
```powershell
python 11_rag_and_search_systems/04_rag_evaluation_and_acls/implementations/acl_freshness_retriever.py
python 11_rag_and_search_systems/04_rag_evaluation_and_acls/implementations/rag_eval_harness.py
# Complete TODOs in exercises/ex_01_eval_and_acl.py, then verify:
python 11_rag_and_search_systems/04_rag_evaluation_and_acls/exercises/verify_ex_01.py
```
