"""Word2Vec (Skip-gram with Negative Sampling) & Two-Stage Hybrid Search.

Zero external dependencies (pure Python). Demonstrates:
1. Skip-gram with Negative Sampling (SGNS) weight updates via sigmoid.
2. Bi-Encoder (fast dot product) vs Cross-Encoder (slow pairwise interaction)
   vs BM25 on exact-code queries and semantic synonym queries.
3. Reciprocal Rank Fusion (RRF) combining BM25 + Bi-Encoder.
4. BIO-tagging helper for Named Entity Recognition (NER).
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

from bm25_from_scratch import BM25Retriever, tokenize


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def cosine_sim(a: List[float], b: List[float]) -> float:
    na = math.sqrt(dot(a, a))
    nb = math.sqrt(dot(b, b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot(a, b) / (na * nb)


class SkipGramNegativeSampling:
    """Minimal pure-Python Word2Vec SGNS trainer."""

    def __init__(self, vocab: List[str], dim: int = 16, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.vocab = vocab
        self.word_to_id = {w: i for i, w in enumerate(vocab)}
        self.dim = dim
        scale = 0.1 / math.sqrt(dim)
        # Center (W_in) and Context (W_out) embedding tables
        self.W_in = [
            [rng.uniform(-scale, scale) for _ in range(dim)] for _ in vocab
        ]
        self.W_out = [[0.0 for _ in range(dim)] for _ in vocab]

    def train_pair(
        self,
        center_id: int,
        pos_id: int,
        neg_ids: List[int],
        lr: float = 0.05,
    ) -> float:
        """One SGNS SGD step: push center & pos together, push center & negs apart."""
        v_c = self.W_in[center_id]
        loss = 0.0
        grad_c = [0.0] * self.dim

        # Positive target (label = 1): minimize -log(sigmoid(v_c . u_pos))
        u_pos = self.W_out[pos_id]
        p_pos = sigmoid(dot(v_c, u_pos))
        loss -= math.log(max(1e-12, p_pos))
        err_pos = p_pos - 1.0  # dL/dz for positive label 1
        for d in range(self.dim):
            grad_c[d] += err_pos * u_pos[d]
            u_pos[d] -= lr * err_pos * v_c[d]

        # Negative targets (label = 0): minimize -log(sigmoid(-v_c . u_neg))
        for neg_id in neg_ids:
            u_neg = self.W_out[neg_id]
            p_neg = sigmoid(dot(v_c, u_neg))
            loss -= math.log(max(1e-12, 1.0 - p_neg))
            err_neg = p_neg  # dL/dz for negative label 0
            for d in range(self.dim):
                grad_c[d] += err_neg * u_neg[d]
                u_neg[d] -= lr * err_neg * v_c[d]

        for d in range(self.dim):
            v_c[d] -= lr * grad_c[d]

        return loss


class ToyConceptBiEncoder:
    """Simulates a dense Bi-Encoder using learned/curated semantic concept axes.

    Axes: [memory_oom, networking_nccl, auth_security, hardware_cooling, exact_code_blindness]
    Notice: Dense embeddings capture synonyms ("OOM" <-> "out of memory" <-> "VRAM"),
    but compress rare alphanumeric codes ("ERR-4092", "SKU-991A") poorly.
    """

    CONCEPT_MAP: Dict[str, List[float]] = {
        "oom": [1.0, 0.0, 0.0, 0.0],
        "memory": [0.95, 0.0, 0.0, 0.0],
        "cuda": [0.7, 0.1, 0.0, 0.0],
        "vram": [0.95, 0.0, 0.0, 0.0],
        "activation": [0.6, 0.0, 0.0, 0.0],
        "checkpointing": [0.6, 0.0, 0.0, 0.0],
        "nccl": [0.0, 1.0, 0.0, 0.0],
        "infiniband": [0.0, 0.9, 0.0, 0.0],
        "timeout": [0.0, 0.7, 0.0, 0.0],
        "network": [0.0, 0.9, 0.0, 0.0],
        "password": [0.0, 0.0, 1.0, 0.0],
        "authentication": [0.0, 0.0, 0.95, 0.0],
        "fan": [0.0, 0.0, 0.0, 1.0],
        "cooling": [0.0, 0.0, 0.0, 0.95],
        "chassis": [0.0, 0.0, 0.0, 0.7],
    }

    def encode(self, text: str) -> List[float]:
        vec = [0.0, 0.0, 0.0, 0.0]
        for tok in tokenize(text):
            if tok in self.CONCEPT_MAP:
                for i, val in enumerate(self.CONCEPT_MAP[tok]):
                    vec[i] += val
        return vec


def reciprocal_rank_fusion(
    rankings: List[List[int]], k: int = 60
) -> List[Tuple[int, float]]:
    """Combine multiple ranked doc-ID lists via RRF: sum 1 / (k + rank)."""
    fused: Dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def bio_tag_example(tokens: List[str], entities: Dict[Tuple[int, int], str]) -> List[str]:
    """Convert character/token spans into BIO tags for NER."""
    tags = ["O"] * len(tokens)
    for (start, end), label in entities.items():
        if start < len(tokens):
            tags[start] = f"B-{label}"
            for i in range(start + 1, min(end, len(tokens))):
                tags[i] = f"I-{label}"
    return tags


if __name__ == "__main__":
    # 1. Word2Vec SGNS sanity check
    sgns = SkipGramNegativeSampling(["cuda", "oom", "memory", "banana"], dim=8)
    for _ in range(80):
        sgns.train_pair(0, 1, [3], lr=0.1)
        sgns.train_pair(0, 2, [3], lr=0.1)
    print(
        "SGNS trained: sim(cuda, oom)=",
        round(cosine_sim(sgns.W_in[0], sgns.W_out[1]), 3),
        "vs sim(cuda, banana)=",
        round(cosine_sim(sgns.W_in[0], sgns.W_out[3]), 3),
    )

    # 2. BM25 vs Bi-Encoder vs Hybrid RRF
    docs = [
        "Runbook ERR-4092: CUDA out-of-memory during gradient accumulation.",
        "Runbook ERR-5011: NCCL all-reduce timeout across InfiniBand nodes.",
        "Guide: Reduce VRAM usage with activation checkpointing.",
        "Catalog SKU-991A: Replacement cooling fan for 4U chassis.",
    ]
    bm25 = BM25Retriever()
    bm25.fit(docs)
    bi = ToyConceptBiEncoder()
    doc_vecs = [bi.encode(d) for d in docs]

    for query in ["ERR-4092", "running out of VRAM"]:
        bm25_rank = [doc_id for doc_id, _ in bm25.score_query(query)]
        q_vec = bi.encode(query)
        bi_scored = sorted(
            [(i, cosine_sim(q_vec, dv)) for i, dv in enumerate(doc_vecs)],
            key=lambda x: x[1],
            reverse=True,
        )
        bi_rank = [doc_id for doc_id, _ in bi_scored]
        rrf_rank = reciprocal_rank_fusion([bm25_rank, bi_rank])
        print(f"\nQuery: {query!r}")
        print(f"  BM25 top doc      : {bm25_rank[:1]}")
        print(f"  Bi-Encoder top doc: {bi_rank[:1]} (scores={[round(s, 2) for _, s in bi_scored]})")
        print(f"  Hybrid RRF top doc: {[d for d, _ in rrf_rank[:1]]}")

    # 3. BIO Tagging demo
    toks = ["OpenAI", "released", "GPT-4", "in", "San", "Francisco"]
    tags = bio_tag_example(toks, {(0, 1): "ORG", (4, 6): "LOC"})
    print("\nNER BIO tags:", list(zip(toks, tags)))
