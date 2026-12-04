"""
Exercise 11.2.1: Hybrid Search (BM25 + Dense + RRF) & ColBERT MaxSim.

Complete the 4 TODO functions below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Tuple[str, float]]],
    k: int = 60,
    top_n: int = 5,
) -> List[Tuple[str, float]]:
    """
    TODO 1: Merge multiple ranked lists using Reciprocal Rank Fusion (RRF).
    Formula:
        RRF(d) = sum_{r in rankers} 1 / (k + rank_r(d))
    Note: `rank_r(d)` is 1-indexed (the top item in a list has rank 1, not 0).
    Return a list of (doc_id, rrf_score) sorted descending by rrf_score, truncated to top_n.
    """
    raise NotImplementedError("Implement reciprocal_rank_fusion")


def colbert_maxsim(
    query_token_vecs: Sequence[Sequence[float]],
    doc_token_vecs: Sequence[Sequence[float]],
) -> float:
    """
    TODO 2: Compute ColBERT MaxSim late-interaction score:
        Score(q, d) = sum_{i in q_toks} max_{j in d_toks} <q_i, d_j>

    Hint:
      - If either query_token_vecs or doc_token_vecs is empty, return 0.0.
      - For each query token vector q_i, find the maximum dot product <q_i, d_j>
        across all document token vectors d_j, and sum those maxima.
    """
    raise NotImplementedError("Implement colbert_maxsim")


def bm25_term_score(
    tf: int,
    df: int,
    num_docs: int,
    doc_len: int,
    avg_doc_len: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """
    TODO 3: Compute the Okapi BM25 contribution for a single query term in one document.
    Formulas:
        idf = log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
        denom = tf + k1 * (1.0 - b + b * (doc_len / avg_doc_len))
        score = idf * (tf * (k1 + 1.0)) / denom
    """
    raise NotImplementedError("Implement bm25_term_score")


def evaluate_recall_and_mrr(
    predictions: Sequence[Sequence[str]],
    gold_doc_ids: Sequence[str],
    k: int = 5,
) -> Tuple[float, float]:
    """
    TODO 4: Compute (Recall@k, MRR@k) across a batch of queries.
    - Recall@k: 1.0 if gold_doc_id is in preds[:k] else 0.0, averaged over queries.
    - MRR@k:    1 / (1-indexed rank of gold_doc_id in preds[:k]) else 0.0, averaged.
    """
    raise NotImplementedError("Implement evaluate_recall_and_mrr")
