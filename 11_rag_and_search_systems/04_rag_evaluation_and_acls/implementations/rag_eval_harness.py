"""
25-Question Golden RAG Evaluation Harness.

Measures Retriever and Generator errors SEPARATELY:
  - Retriever: Recall@K, MRR, NDCG@K, Context Precision
  - Generator: Claim-level Faithfulness, Answer Relevance
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple


def _tokens(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


# ---------------------------------------------------------------------------
# 1. Retriever Metrics
# ---------------------------------------------------------------------------

def recall_at_k(retrieved: Sequence[str], relevant: Set[str], k: int = 5) -> float:
    if not relevant:
        return 1.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def context_precision(retrieved: Sequence[str], relevant: Set[str], k: int = 5) -> float:
    """Precision_ctx = relevant_retrieved / total_retrieved."""
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / len(top)


def mrr_at_k(retrieved: Sequence[str], relevant: Set[str], k: int = 5) -> float:
    for idx, doc_id in enumerate(retrieved[:k]):
        if doc_id in relevant:
            return 1.0 / (idx + 1)
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Set[str], k: int = 5) -> float:
    top = retrieved[:k]
    dcg = sum(
        1.0 / math.log2(idx + 2)
        for idx, doc_id in enumerate(top)
        if doc_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return dcg / idcg if idcg > 0.0 else 0.0


# ---------------------------------------------------------------------------
# 2. Generator Metrics (Claim-Level Faithfulness & Answer Relevance)
# ---------------------------------------------------------------------------

def claim_faithfulness(
    generated_claims: Sequence[str], context_texts: Sequence[str]
) -> float:
    """
    Fraction of atomic claims in the generated answer that are supported by
    the retrieved context (measured via content-token entailment >= 0.65).
    """
    if not generated_claims:
        return 1.0
    ctx_toks = set()
    for txt in context_texts:
        ctx_toks.update(_tokens(txt))

    supported = 0
    for claim in generated_claims:
        c_toks = _tokens(claim)
        if not c_toks:
            continue
        overlap = len(c_toks & ctx_toks) / len(c_toks)
        if overlap >= 0.65:
            supported += 1
    return supported / len(generated_claims)


def answer_relevance(query: str, answer: str) -> float:
    """Measures whether the generated answer actually addresses the query's terms."""
    q_toks = {t for t in _tokens(query) if len(t) > 2}
    a_toks = _tokens(answer)
    if not q_toks:
        return 1.0
    return len(q_toks & a_toks) / len(q_toks)


# ---------------------------------------------------------------------------
# 3. 25-Question Golden Dataset & Evaluation Runner
# ---------------------------------------------------------------------------

@dataclass
class GoldenCase:
    qid: str
    query: str
    relevant_docs: Set[str]
    baseline_retrieved: List[str]
    reranked_retrieved: List[str]
    baseline_claims: List[str]
    reranked_claims: List[str]


def build_25_golden_cases() -> Tuple[Dict[str, str], List[GoldenCase]]:
    docs: Dict[str, str] = {}
    cases: List[GoldenCase] = []
    for i in range(1, 26):
        gold_id = f"doc_{i:02d}"
        distractor_a = f"dist_a_{i:02d}"
        distractor_b = f"dist_b_{i:02d}"
        docs[gold_id] = f"service_{i} uses port_{8000+i} and policy_v{i} for failover"
        docs[distractor_a] = f"unrelated archive note {i} about legacy billing"
        docs[distractor_b] = f"general overview document {i} without port numbers"

        # Baseline retriever sometimes puts gold at rank 4 or misses top-5 (every 5th query)
        if i % 5 == 0:
            base_ret = [distractor_a, distractor_b, "noise_1", "noise_2", "noise_3"]
            base_claims = [f"service_{i} uses port_9999"]  # hallucinated when context missing!
        else:
            base_ret = [distractor_a, distractor_b, gold_id, "noise_1", "noise_2"]
            base_claims = [f"service_{i} uses port_{8000+i}"]

        # Reranked retriever promotes gold_id to rank 1
        rerank_ret = [gold_id, distractor_a, distractor_b, "noise_1", "noise_2"]
        rerank_claims = [
            f"service_{i} uses port_{8000+i}",
            f"service_{i} uses policy_v{i} for failover",
        ]

        cases.append(
            GoldenCase(
                qid=f"q_{i:02d}",
                query=f"What port and policy does service_{i} use?",
                relevant_docs={gold_id},
                baseline_retrieved=base_ret,
                reranked_retrieved=rerank_ret,
                baseline_claims=base_claims,
                reranked_claims=rerank_claims,
            )
        )
    return docs, cases


def evaluate_suite() -> None:
    docs, cases = build_25_golden_cases()
    for label, use_rerank in [("Baseline Dense", False), ("Hybrid + Reranker", True)]:
        r5s, mrrs, ndcgs, precs, faiths, rels = [], [], [], [], [], []
        for c in cases:
            ret = c.reranked_retrieved if use_rerank else c.baseline_retrieved
            claims = c.reranked_claims if use_rerank else c.baseline_claims
            ctx = [docs.get(did, "") for did in ret[:5]]

            r5s.append(recall_at_k(ret, c.relevant_docs, k=5))
            mrrs.append(mrr_at_k(ret, c.relevant_docs, k=5))
            ndcgs.append(ndcg_at_k(ret, c.relevant_docs, k=5))
            precs.append(context_precision(ret, c.relevant_docs, k=5))
            faiths.append(claim_faithfulness(claims, ctx))
            rels.append(answer_relevance(c.query, " ".join(claims)))

        n = len(cases)
        print(f"=== {label} (N={n} golden queries) ===")
        print(f"  Recall@5          : {sum(r5s)/n:.3f}")
        print(f"  MRR@5             : {sum(mrrs)/n:.3f}")
        print(f"  NDCG@5            : {sum(ndcgs)/n:.3f}")
        print(f"  Context Precision : {sum(precs)/n:.3f}")
        print(f"  Claim Faithfulness: {sum(faiths)/n:.3f}")
        print(f"  Answer Relevance  : {sum(rels)/n:.3f}\n")


if __name__ == "__main__":
    evaluate_suite()
