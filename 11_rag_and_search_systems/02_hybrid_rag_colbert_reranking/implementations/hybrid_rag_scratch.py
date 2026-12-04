"""
From-Scratch Hybrid RAG: Parent-Document Chunker, BM25, Dense Bi-Encoder,
Reciprocal Rank Fusion (RRF), ColBERT MaxSim, Cross-Encoder Reranker, and HyDE.

Pure Python (standard library only) so every scoring step is transparent.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


def tokenize(text: str) -> List[str]:
    """Preserve alphanumeric IDs, error codes (e.g. err_conn_0x4f), and words."""
    return re.findall(r"[a-z0-9_]+", text.lower())


# ---------------------------------------------------------------------------
# 1. Parent-Document (Small-to-Big) Chunker
# ---------------------------------------------------------------------------

@dataclass
class ChildChunk:
    chunk_id: str
    parent_id: str
    text: str


@dataclass
class ParentDoc:
    parent_id: str
    text: str


def build_parent_child_chunks(
    docs: Sequence[Tuple[str, str]],
    parent_words: int = 80,
    child_words: int = 24,
    child_overlap: int = 6,
) -> Tuple[Dict[str, ParentDoc], List[ChildChunk]]:
    """
    Split each document into large Parent windows (for LLM context) and small
    Child chunks (for sharp retrieval precision).
    """
    parents: Dict[str, ParentDoc] = {}
    children: List[ChildChunk] = []

    for doc_id, text in docs:
        words = text.split()
        p_idx = 0
        for p_start in range(0, max(len(words), 1), parent_words):
            p_slice = words[p_start : p_start + parent_words]
            if not p_slice:
                continue
            pid = f"{doc_id}#p{p_idx}"
            parents[pid] = ParentDoc(parent_id=pid, text=" ".join(p_slice))
            p_idx += 1

            step = max(child_words - child_overlap, 1)
            c_idx = 0
            for c_start in range(0, len(p_slice), step):
                c_slice = p_slice[c_start : c_start + child_words]
                if not c_slice:
                    continue
                cid = f"{pid}#c{c_idx}"
                children.append(
                    ChildChunk(chunk_id=cid, parent_id=pid, text=" ".join(c_slice))
                )
                c_idx += 1
                if c_start + child_words >= len(p_slice):
                    break

    return parents, children


# ---------------------------------------------------------------------------
# 2. Okapi BM25 Sparse Retriever
# ---------------------------------------------------------------------------

class BM25Retriever:
    """Exact lexical retriever using Okapi BM25."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: List[str] = []
        self.doc_len: List[int] = []
        self.avgdl: float = 0.0
        self.tf: List[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self.idf: Dict[str, float] = {}

    def index(self, items: Sequence[Tuple[str, str]]) -> None:
        self.doc_ids = []
        self.doc_len = []
        self.tf = []
        self.df = Counter()

        for doc_id, text in items:
            toks = tokenize(text)
            counts = Counter(toks)
            self.doc_ids.append(doc_id)
            self.doc_len.append(len(toks))
            self.tf.append(counts)
            for term in counts:
                self.df[term] += 1

        n = len(self.doc_ids)
        self.avgdl = sum(self.doc_len) / max(n, 1)
        self.idf = {
            term: math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self.df.items()
        }

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        q_toks = tokenize(query)
        scores: List[Tuple[float, str]] = []
        for idx, doc_id in enumerate(self.doc_ids):
            dl = self.doc_len[idx]
            tf_map = self.tf[idx]
            score = 0.0
            for term in q_toks:
                if term not in tf_map:
                    continue
                f = tf_map[term]
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9)))
                score += idf * (f * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((score, doc_id))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [(doc_id, s) for s, doc_id in scores[:top_k]]


# ---------------------------------------------------------------------------
# 3. Lightweight Semantic Dense Bi-Encoder Simulator
# ---------------------------------------------------------------------------

# Maps technical/semantic synonyms into a shared 64-dim concept space while
# intentionally under-representing rare exact hex/error codes (mirroring real
# dense encoders like BGE/OpenAI on out-of-vocabulary identifiers).
CONCEPT_SYNONYMS: Dict[str, List[str]] = {
    "network": ["connection", "socket", "timeout", "tcp", "tls", "handshake", "retry", "reset"],
    "database": ["postgres", "sql", "query", "deadlock", "transaction", "pool", "index"],
    "auth": ["token", "jwt", "oauth", "permission", "expired", "unauthorized", "secret"],
    "memory": ["oom", "heap", "cache", "eviction", "ram", "allocation", "buffer"],
    "deploy": ["kubernetes", "pod", "container", "rollout", "crashloop", "healthcheck"],
}


def _hashed_embed(text: str, dim: int = 64) -> List[float]:
    vec = [0.0] * dim
    toks = tokenize(text)
    for tok in toks:
        # Semantic concept projection
        matched_concept = False
        for concept, words in CONCEPT_SYNONYMS.items():
            if tok == concept or tok in words:
                idx = sum(ord(c) for c in concept) % dim
                vec[idx] += 2.0
                matched_concept = True
        # Character 3-gram hashing (smooths paraphrases, blurs exact rare codes)
        padded = f"<{tok}>"
        weight = 0.4 if matched_concept else 0.25
        for i in range(max(len(padded) - 2, 1)):
            tri = padded[i : i + 3]
            idx = hash(tri) % dim
            vec[idx] += weight
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0.0 else vec


class DenseBiEncoderRetriever:
    """Bi-encoder: embeds docs & queries independently into fixed vectors."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.doc_vecs: Dict[str, List[float]] = {}

    def index(self, items: Sequence[Tuple[str, str]]) -> None:
        self.doc_vecs = {
            doc_id: _hashed_embed(text, self.dim) for doc_id, text in items
        }

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        q_vec = _hashed_embed(query, self.dim)
        scored = [
            (sum(a * b for a, b in zip(q_vec, d_vec)), doc_id)
            for doc_id, d_vec in self.doc_vecs.items()
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(doc_id, score) for score, doc_id in scored[:top_k]]


# ---------------------------------------------------------------------------
# 4. Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Tuple[str, float]]],
    k: int = 60,
    top_n: int = 10,
) -> List[Tuple[str, float]]:
    """
    Merge multiple rankers without calibrating incompatible raw scores.
    Formula: RRF(d) = sum_{r in rankers} 1 / (k + rank_r(d)), 1-indexed ranks.
    """
    rrf_scores: Dict[str, float] = defaultdict(float)
    for r_list in ranked_lists:
        for rank_0, (doc_id, _) in enumerate(r_list):
            rank_1 = rank_0 + 1
            rrf_scores[doc_id] += 1.0 / (k + rank_1)

    merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return merged[:top_n]


# ---------------------------------------------------------------------------
# 5. ColBERT MaxSim Late Interaction & Cross-Encoder Reranker
# ---------------------------------------------------------------------------

def colbert_maxsim(
    query_token_vecs: Sequence[Sequence[float]],
    doc_token_vecs: Sequence[Sequence[float]],
) -> float:
    """
    ColBERT MaxSim late interaction:
    Score(q, d) = sum_{i in q_toks} max_{j in d_toks} <q_i, d_j>
    """
    if not query_token_vecs or not doc_token_vecs:
        return 0.0
    total = 0.0
    for q_vec in query_token_vecs:
        best = max(
            sum(a * b for a, b in zip(q_vec, d_vec))
            for d_vec in doc_token_vecs
        )
        total += best
    return total


class CrossEncoderReranker:
    """
    Simulates a Stage-2 Cross-Encoder that inspects (query, doc) jointly:
    - Exact token & rare-identifier coverage
    - Adjacent bigram / phrase proximity
    - Dense semantic alignment
    """

    def __init__(self, doc_texts: Dict[str, str]) -> None:
        self.doc_texts = doc_texts

    def score_pair(self, query: str, doc_text: str) -> float:
        q_toks = tokenize(query)
        d_toks = tokenize(doc_text)
        if not q_toks or not d_toks:
            return 0.0

        d_set = set(d_toks)
        # 1. Token coverage (rewards exact match on codes/acronyms heavily)
        exact_hits = sum(1.0 for t in q_toks if t in d_set) / len(q_toks)

        # 2. Bigram proximity (joint query-doc phrase structure)
        q_bigrams = set(zip(q_toks, q_toks[1:]))
        d_bigrams = set(zip(d_toks, d_toks[1:]))
        bigram_bonus = (
            len(q_bigrams & d_bigrams) / len(q_bigrams) if q_bigrams else 0.0
        )

        # 3. Semantic vector alignment
        qv = _hashed_embed(query)
        dv = _hashed_embed(doc_text)
        sem = sum(a * b for a, b in zip(qv, dv))

        return 0.50 * exact_hits + 0.25 * bigram_bonus + 0.25 * sem

    def rerank(
        self, query: str, candidate_ids: Sequence[str], top_k: int = 5
    ) -> List[Tuple[str, float]]:
        scored = [
            (self.score_pair(query, self.doc_texts[cid]), cid)
            for cid in candidate_ids
            if cid in self.doc_texts
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(cid, sc) for sc, cid in scored[:top_k]]


# ---------------------------------------------------------------------------
# 6. HyDE (Hypothetical Document Embeddings) & Query Decomposition
# ---------------------------------------------------------------------------

def hyde_expand_query(query: str) -> str:
    """
    HyDE pattern: instead of embedding a short terse question, generate a
    hypothetical answer passage that shares vocabulary with target docs.
    (In production, an LLM generates this; here we expand deterministically.)
    """
    toks = set(tokenize(query))
    expansions: List[str] = [query]
    for concept, words in CONCEPT_SYNONYMS.items():
        if concept in toks or any(w in toks for w in words):
            expansions.append(" ".join(words[:4]))
    return " ".join(expansions)


if __name__ == "__main__":
    # Quick sanity check on RRF and ColBERT MaxSim
    bm25_ranks = [("docA", 14.2), ("docB", 9.1), ("docC", 4.0)]
    dense_ranks = [("docC", 0.89), ("docA", 0.84), ("docD", 0.77)]
    fused = reciprocal_rank_fusion([bm25_ranks, dense_ranks], k=60, top_n=4)
    print("RRF fused:", [(d, round(s, 5)) for d, s in fused])

    q_toks = [[1.0, 0.0], [0.0, 1.0]]
    d_toks = [[0.9, 0.1], [0.2, 0.8], [0.0, 0.0]]
    print("ColBERT MaxSim:", round(colbert_maxsim(q_toks, d_toks), 3))
