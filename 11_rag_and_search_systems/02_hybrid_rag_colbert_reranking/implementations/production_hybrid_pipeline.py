"""
Production Two-Stage Hybrid RAG Pipeline Benchmark.

Demonstrates why pure Dense retrieval fails on exact technical identifiers
(e.g., ERR_CONN_RESET_0x4F, CVE-2024-3094, kubectl flags) and how:
  Stage 1: BM25 + Dense + RRF (top-20)
  Stage 2: Cross-Encoder Rerank (top-5) + Parent-Document expansion
fixes both Recall@5 and MRR.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from hybrid_rag_scratch import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseBiEncoderRetriever,
    build_parent_child_chunks,
    hyde_expand_query,
    reciprocal_rank_fusion,
)


CORPUS: List[Tuple[str, str]] = [
    (
        "runbook_net_01",
        "When the payment gateway throws ERR_CONN_RESET_0x4F during TLS handshake, "
        "check upstream NAT port exhaustion and set tcp_keepalive_time to 60 seconds.",
    ),
    (
        "runbook_net_02",
        "General network connection timeouts and socket retries happen when load "
        "balancers drop idle TCP connections after 300 seconds.",
    ),
    (
        "runbook_db_01",
        "Postgres SQLSTATE_40P01 indicates a transaction deadlock on the orders table. "
        "Acquire row locks in ascending order of account_id to prevent cycles.",
    ),
    (
        "runbook_db_02",
        "Database connection pool exhaustion causes query timeouts under heavy load. "
        "Increase max_connections or tune PgBouncer pool_size.",
    ),
    (
        "runbook_k8s_01",
        "Pod CrashLoopBackOff with ExitCode_137 means the Linux OOM killer terminated "
        "the container after exceeding memory limits in the deployment manifest.",
    ),
    (
        "runbook_auth_01",
        "OAuth JWT validation fails with AUTH_SIG_MISMATCH_V2 when the JWKS key "
        "rotation cache is stale beyond 15 minutes.",
    ),
    (
        "runbook_sec_01",
        "Patch OpenSSH immediately for CVE-2024-3094 by pinning liblzma to 5.4.6 "
        "and verifying SHA256 checksums on build artifacts.",
    ),
    (
        "runbook_cache_01",
        "Redis eviction spikes occur when maxmemory-policy is set to allkeys-lru "
        "without reserving headroom for replication buffers.",
    ),
]

EVAL_QUERIES: List[Tuple[str, str]] = [
    ("How do I fix ERR_CONN_RESET_0x4F in payment gateway?", "runbook_net_01"),
    ("What causes SQLSTATE_40P01 in Postgres?", "runbook_db_01"),
    ("Container failed with ExitCode_137 on Kubernetes", "runbook_k8s_01"),
    ("Why am I seeing AUTH_SIG_MISMATCH_V2 on JWT?", "runbook_auth_01"),
    ("Remediation steps for CVE-2024-3094", "runbook_sec_01"),
    ("Connection timeout when database pool is full", "runbook_db_02"),
]


def eval_metrics(
    predictions: Sequence[List[str]], gold_ids: Sequence[str], k: int = 5
) -> Tuple[float, float]:
    recalls = []
    rrs = []
    for preds, gold in zip(predictions, gold_ids):
        top = preds[:k]
        recalls.append(1.0 if gold in top else 0.0)
        rr = 0.0
        for idx, doc_id in enumerate(top):
            if doc_id == gold:
                rr = 1.0 / (idx + 1)
                break
        rrs.append(rr)
    return sum(recalls) / len(recalls), sum(rrs) / len(rrs)


def run_pipeline_comparison() -> None:
    parents, children = build_parent_child_chunks(CORPUS, parent_words=60, child_words=24)
    child_items = [(c.chunk_id, c.text) for c in children]
    child_to_parent = {c.chunk_id: c.parent_id for c in children}
    doc_texts = {doc_id: text for doc_id, text in CORPUS}

    bm25 = BM25Retriever()
    bm25.index(CORPUS)

    dense = DenseBiEncoderRetriever()
    dense.index(CORPUS)

    reranker = CrossEncoderReranker(doc_texts)

    gold = [g for _, g in EVAL_QUERIES]
    dense_preds, bm25_preds, hybrid_preds, rerank_preds = [], [], [], []

    for query, _ in EVAL_QUERIES:
        d_res = dense.search(hyde_expand_query(query), top_k=5)
        b_res = bm25.search(query, top_k=5)
        fused = reciprocal_rank_fusion([b_res, d_res], k=60, top_n=6)
        reranked = reranker.rerank(query, [doc_id for doc_id, _ in fused], top_k=5)

        dense_preds.append([d for d, _ in d_res])
        bm25_preds.append([d for d, _ in b_res])
        hybrid_preds.append([d for d, _ in fused])
        rerank_preds.append([d for d, _ in reranked])

    print(f"Parent windows: {len(parents)}, Child chunks: {len(children)}")
    print("-" * 52)
    print(f"{'Pipeline':<24} | {'Recall@5':<10} | {'MRR@5':<10}")
    print("-" * 52)
    for name, preds in [
        ("Dense Only", dense_preds),
        ("BM25 Only", bm25_preds),
        ("Hybrid (BM25+Dense+RRF)", hybrid_preds),
        ("Hybrid + Reranker", rerank_preds),
    ]:
        r5, mrr = eval_metrics(preds, gold, k=5)
        print(f"{name:<24} | {r5:<10.3f} | {mrr:<10.3f}")

    # Demonstrate Parent-Document expansion on the first query
    sample_q = EVAL_QUERIES[0][0]
    top_doc = rerank_preds[0][0]
    matching_children = [c for c in children if c.chunk_id.startswith(top_doc)]
    if matching_children:
        p_id = child_to_parent[matching_children[0].chunk_id]
        print(f"\nSample Query: {sample_q}")
        print(f"Top Reranked Doc: {top_doc} -> Parent Window: {p_id}")


if __name__ == "__main__":
    run_pipeline_comparison()
