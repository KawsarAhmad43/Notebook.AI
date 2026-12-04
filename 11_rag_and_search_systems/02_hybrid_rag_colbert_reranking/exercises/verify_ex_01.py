"""
Automated verification for Exercise 11.2.1 (ex_01_hybrid_rrf_rerank.py).
Run: python verify_ex_01.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "implementations"))
)

import ex_01_hybrid_rrf_rerank as ex  # noqa: E402
from hybrid_rag_scratch import BM25Retriever, CrossEncoderReranker, DenseBiEncoderRetriever  # noqa: E402
from production_hybrid_pipeline import CORPUS, EVAL_QUERIES  # noqa: E402


def test_rrf() -> None:
    l1 = [("d1", 100.0), ("d2", 50.0), ("d3", 10.0)]
    l2 = [("d2", 0.99), ("d3", 0.95), ("d1", 0.50)]
    res = ex.reciprocal_rank_fusion([l1, l2], k=60, top_n=3)
    # d2: 1/62 + 1/61; d1: 1/61 + 1/63; d3: 1/63 + 1/62 -> d2 wins!
    assert res[0][0] == "d2", f"Expected d2 first, got {res}"
    expected_d2 = (1.0 / 62.0) + (1.0 / 61.0)
    assert math.isclose(res[0][1], expected_d2, rel_tol=1e-6)
    print("[PASS] reciprocal_rank_fusion")


def test_colbert_maxsim() -> None:
    q = [[1.0, 0.0], [0.0, 1.0]]
    d = [[0.8, 0.2], [0.1, 0.9]]
    # token 0 max dot = 0.8; token 1 max dot = 0.9 -> sum = 1.7
    score = ex.colbert_maxsim(q, d)
    assert math.isclose(score, 1.7, abs_tol=1e-6), f"Expected 1.7, got {score}"
    assert ex.colbert_maxsim([], d) == 0.0
    print("[PASS] colbert_maxsim")


def test_bm25_term_score() -> None:
    s = ex.bm25_term_score(tf=2, df=1, num_docs=10, doc_len=20, avg_doc_len=20.0)
    idf = math.log((10 - 1 + 0.5) / (1 + 0.5) + 1.0)
    expected = idf * (2 * 2.5) / (2 + 1.5)
    assert math.isclose(s, expected, rel_tol=1e-6)
    print("[PASS] bm25_term_score")


def test_hybrid_beats_dense_on_technical_dataset() -> None:
    bm25 = BM25Retriever()
    bm25.index(CORPUS)
    dense = DenseBiEncoderRetriever()
    dense.index(CORPUS)
    reranker = CrossEncoderReranker({d: t for d, t in CORPUS})

    gold = [g for _, g in EVAL_QUERIES]
    dense_preds, hybrid_rerank_preds = [], []

    for q, _ in EVAL_QUERIES:
        d_res = dense.search(q, top_k=5)
        b_res = bm25.search(q, top_k=5)
        fused = ex.reciprocal_rank_fusion([b_res, d_res], k=60, top_n=6)
        reranked = reranker.rerank(q, [doc_id for doc_id, _ in fused], top_k=5)
        dense_preds.append([d for d, _ in d_res])
        hybrid_rerank_preds.append([d for d, _ in reranked])

    d_rec, d_mrr = ex.evaluate_recall_and_mrr(dense_preds, gold, k=5)
    h_rec, h_mrr = ex.evaluate_recall_and_mrr(hybrid_rerank_preds, gold, k=5)
    assert h_rec >= d_rec and h_mrr > d_mrr, (
        f"Expected Hybrid+Rerank ({h_rec:.3f}, {h_mrr:.3f}) to beat Dense ({d_rec:.3f}, {d_mrr:.3f})"
    )
    print(f"[PASS] Hybrid+RRF+Rerank ({h_rec:.3f} R@5, {h_mrr:.3f} MRR) > Dense ({d_rec:.3f} R@5, {d_mrr:.3f} MRR)")


if __name__ == "__main__":
    test_rrf()
    test_colbert_maxsim()
    test_bm25_term_score()
    test_hybrid_beats_dense_on_technical_dataset()
    print("\nAll 11.02 exercises passed!")
