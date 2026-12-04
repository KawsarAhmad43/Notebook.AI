"""
Automated verification for Exercise 11.4.1 (ex_01_eval_and_acl.py).
Run: python verify_ex_01.py
"""

from __future__ import annotations

import hashlib
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "implementations"))
)

import ex_01_eval_and_acl as ex  # noqa: E402
from rag_eval_harness import build_25_golden_cases, recall_at_k  # noqa: E402


def test_acl_pre_filter() -> None:
    docs = [
        ("exec_1", {"exec"}, 0.99),
        ("exec_2", {"exec"}, 0.95),
        ("exec_3", {"exec"}, 0.92),
        ("eng_1", {"eng", "exec"}, 0.80),
        ("eng_2", {"eng"}, 0.70),
    ]
    res = ex.pre_filter_authorized_docs(docs, user_roles={"eng"}, top_k=2)
    assert res == [("eng_1", 0.80), ("eng_2", 0.70)], f"Unexpected ACL result: {res}"
    print("[PASS] pre_filter_authorized_docs (zero leakage, no empty top-k)")


def test_incremental_hash_diff() -> None:
    existing = {
        "d1": hashlib.sha256(b"hello").hexdigest(),
        "d2": hashlib.sha256(b"old_text").hexdigest(),
        "d3": hashlib.sha256(b"to_remove").hexdigest(),
    }
    incoming = [
        ("d1", "hello"),      # unchanged
        ("d2", "new_text"),   # updated
        ("d4", "brand_new"),  # inserted
    ]
    ins, upd, unch, dele = ex.incremental_hash_diff(existing, incoming)
    assert ins == ["d4"] and upd == ["d2"] and unch == ["d1"] and dele == ["d3"]
    print("[PASS] incremental_hash_diff")


def test_25_question_eval_suite() -> None:
    docs, cases = build_25_golden_cases()
    assert len(cases) == 25

    base_r5, rerank_r5 = [], []
    base_faith, rerank_faith = [], []
    base_prec, rerank_prec = [], []

    for c in cases:
        b_ctx = [docs.get(d, "") for d in c.baseline_retrieved[:5]]
        r_ctx = [docs.get(d, "") for d in c.reranked_retrieved[:5]]

        base_r5.append(recall_at_k(c.baseline_retrieved, c.relevant_docs, k=5))
        rerank_r5.append(recall_at_k(c.reranked_retrieved, c.relevant_docs, k=5))

        base_prec.append(ex.compute_context_precision(c.baseline_retrieved, c.relevant_docs, k=5))
        rerank_prec.append(ex.compute_context_precision(c.reranked_retrieved, c.relevant_docs, k=5))

        base_faith.append(ex.compute_claim_faithfulness(c.baseline_claims, b_ctx))
        rerank_faith.append(ex.compute_claim_faithfulness(c.reranked_claims, r_ctx))

    avg_b_r5 = sum(base_r5) / 25
    avg_r_r5 = sum(rerank_r5) / 25
    avg_b_f = sum(base_faith) / 25
    avg_r_f = sum(rerank_faith) / 25
    avg_b_p = sum(base_prec) / 25
    avg_r_p = sum(rerank_prec) / 25

    assert avg_r_r5 > avg_b_r5
    assert avg_r_f > avg_b_f
    assert math.isclose(avg_r_p, 0.2, abs_tol=1e-6)
    assert avg_b_p < avg_r_p
    print(
        f"[PASS] 25-Q Eval: Recall@5 {avg_b_r5:.2f}->{avg_r_r5:.2f}, "
        f"Faithfulness {avg_b_f:.2f}->{avg_r_f:.2f}, Precision {avg_b_p:.2f}->{avg_r_p:.2f}"
    )


if __name__ == "__main__":
    test_acl_pre_filter()
    test_incremental_hash_diff()
    test_25_question_eval_suite()
    print("\nAll 11.04 exercises passed!")
