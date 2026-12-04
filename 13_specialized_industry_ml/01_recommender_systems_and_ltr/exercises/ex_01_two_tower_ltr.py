"""
Exercise 13.01: Two-Tower Retrieval & Learning-to-Rank Metrics
==============================================================
Complete the 5 TODO functions below using pure Python (no external libraries).
Run `python verify_ex_01.py` from this folder to check your work.
"""

import math
from typing import List, Sequence, Set, Tuple


def l2_normalize(vec: Sequence[float], eps: float = 1e-12) -> List[float]:
    """
    Return the unit-length L2-normalized copy of `vec`.
    If the L2 norm is smaller than `eps`, return a list of zeros of the same length.

    Hint:
      norm = math.sqrt(sum(x * x for x in vec))
    """
    # TODO: Implement l2_normalize
    raise NotImplementedError


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """
    Compute Discounted Cumulative Gain at K:
        DCG@K = sum_{i=0}^{min(k, len(relevances))-1} (2^rel_i - 1) / log2(i + 2)

    Example:
      relevances = [1.0, 0.0, 1.0], k = 3
      -> (2^1 - 1)/log2(2) + 0 + (2^1 - 1)/log2(4) = 1.0 + 0.5 = 1.5
    """
    # TODO: Implement dcg_at_k
    raise NotImplementedError


def ndcg_at_k(ranked_items: Sequence[int], relevant_items: Set[int], k: int) -> float:
    """
    Compute Normalized DCG@K for binary relevance (1.0 if item in relevant_items else 0.0).
    Return 0.0 if `relevant_items` is empty or `k <= 0`.

    Hint:
      1. Build `rels = [1.0 if item in relevant_items else 0.0 for item in ranked_items[:k]]`.
      2. Compute `dcg = dcg_at_k(rels, k)`.
      3. Ideal ordering puts `min(len(relevant_items), k)` ones at the front:
         `ideal_rels = [1.0] * min(len(relevant_items), k)`
         `idcg = dcg_at_k(ideal_rels, k)`
      4. Return `dcg / idcg` (or 0.0 if idcg == 0).
    """
    # TODO: Implement ndcg_at_k
    raise NotImplementedError


def bpr_pair_loss(
    user_vec: Sequence[float],
    pos_vec: Sequence[float],
    neg_vec: Sequence[float],
) -> float:
    """
    Compute the Bayesian Personalized Ranking (BPR) pairwise loss for one triplet:
        diff = dot(user_vec, pos_vec) - dot(user_vec, neg_vec)
        loss = -log(sigmoid(diff)) = log(1 + exp(-diff))

    Hint:
      Use a numerically stable form so large negative `diff` does not overflow:
      - If diff >= 0: math.log1p(math.exp(-diff))
      - Else: -diff + math.log1p(math.exp(diff))
    """
    # TODO: Implement bpr_pair_loss
    raise NotImplementedError


def in_batch_softmax_loss(
    user_vecs: Sequence[Sequence[float]],
    item_vecs: Sequence[Sequence[float]],
    temperature: float = 0.1,
) -> float:
    """
    Compute mean In-Batch InfoNCE (cross-entropy) loss over a batch of B pairs.
    Assume `user_vecs[i]` is paired with `item_vecs[i]`, and all `item_vecs[j]`
    for j != i act as in-batch negatives.

    Steps:
      1. L2-normalize each vector in `user_vecs` and `item_vecs`.
      2. For each row i in 0..B-1:
         - Compute logits[j] = dot(u_i, v_j) / temperature for j in 0..B-1.
         - Compute log-softmax stably:
             m = max(logits)
             log_denom = m + math.log(sum(math.exp(l - m) for l in logits))
             row_loss = -(logits[i] - log_denom)
      3. Return the average `row_loss` across all B rows.
    """
    # TODO: Implement in_batch_softmax_loss
    raise NotImplementedError


def retrieve_top_k(
    user_vec: Sequence[float],
    item_vecs: Sequence[Sequence[float]],
    k: int,
    exclude_ids: Set[int] | None = None,
) -> List[Tuple[int, float]]:
    """
    Score all items by cosine similarity (dot product of L2-normalized vectors),
    skipping any item ID in `exclude_ids`, and return the top `k` `(item_id, score)`
    pairs sorted by descending score.
    """
    # TODO: Implement retrieve_top_k
    raise NotImplementedError
