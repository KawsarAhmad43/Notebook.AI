"""Automated verification for Exercise 06.2.1 (BM25 vs Dense Bi-Encoder)."""

import math
from ex_01_bm25_vs_dense import BM25Index, bm25_term_score, compute_idf, tokenize


def run_tests() -> None:
    # 1. Unit test IDF
    idf = compute_idf(num_docs=100, doc_freq=1)
    expected_idf = math.log(1.0 + (100 - 1 + 0.5) / (1 + 0.5))
    assert abs(idf - expected_idf) < 1e-6, f"IDF mismatch: {idf} vs {expected_idf}"

    # 2. Unit test k1 saturation: tf=100 should NOT be 100x larger than tf=1
    s1 = bm25_term_score(tf=1, doc_len=10, avgdl=10.0, idf=2.0, k1=1.5, b=0.75)
    s100 = bm25_term_score(tf=100, doc_len=10, avgdl=10.0, idf=2.0, k1=1.5, b=0.75)
    assert s100 < 3.0 * s1, f"k1 saturation failed: s1={s1:.2f}, s100={s100:.2f}"

    # 3. Unit test b length normalization: shorter doc with same tf=1 scores higher
    s_short = bm25_term_score(tf=1, doc_len=5, avgdl=20.0, idf=2.0, k1=1.5, b=0.75)
    s_long = bm25_term_score(tf=1, doc_len=50, avgdl=20.0, idf=2.0, k1=1.5, b=0.75)
    assert s_short > s_long, "Shorter document with equal TF must score higher when b > 0."

    # 4. Exact-code vs semantic recall comparison
    docs = [
        "Runbook ERR-4092: CUDA out-of-memory during gradient accumulation.",
        "Runbook ERR-5011: NCCL all-reduce timeout across InfiniBand nodes.",
        "Guide: Reduce VRAM usage with activation checkpointing.",
        "Catalog SKU-991A: Replacement cooling fan for 4U GPU chassis.",
    ]
    index = BM25Index(k1=1.5, b=0.75)
    index.fit(docs)

    res_err = index.search("ERR-4092", top_k=2)
    assert res_err and res_err[0][0] == 0, f"Expected doc 0 for ERR-4092, got {res_err}"

    res_sku = index.search("SKU-991A", top_k=2)
    assert res_sku and res_sku[0][0] == 3, f"Expected doc 3 for SKU-991A, got {res_sku}"

    # Semantic synonym query ("VRAM" appears in doc 2, not doc 0)
    res_sem = index.search("out of VRAM", top_k=2)
    assert res_sem and res_sem[0][0] == 2, f"Expected doc 2 for 'out of VRAM', got {res_sem}"

    print("ALL TESTS PASSED: BM25 IDF, saturation, length norm & exact-code retrieval verified!")


if __name__ == "__main__":
    run_tests()
