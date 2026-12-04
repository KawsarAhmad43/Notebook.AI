"""From-scratch BM25 (Okapi BM25) lexical retriever and TF-IDF comparison.

Zero external dependencies. Implements:
- Regex tokenization preserving alphanumeric codes (e.g., ERR-4092, SKU-991A).
- Inverted index for O(postings) query evaluation.
- Robertson-Sparck Jones IDF with +1 smoothing to stay non-negative.
- BM25 scoring with k1 (term-frequency saturation) and b (length normalization).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Dict, List, Tuple


TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    """Lowercase tokenizer that keeps hyphenated error/SKU codes intact."""
    return TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Okapi BM25 lexical retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: List[str] = []
        self.doc_lens: List[int] = []
        self.avgdl: float = 0.0
        self.N: int = 0
        self.idf: Dict[str, float] = {}
        # term -> list of (doc_id, term_freq)
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    def fit(self, documents: List[str]) -> None:
        """Build inverted index and precompute IDF weights."""
        self.docs = documents
        self.N = len(documents)
        self.doc_lens = []
        self.postings = defaultdict(list)
        df: Counter[str] = Counter()

        for doc_id, doc in enumerate(documents):
            tokens = tokenize(doc)
            self.doc_lens.append(len(tokens))
            tf = Counter(tokens)
            for term, freq in tf.items():
                self.postings[term].append((doc_id, freq))
                df[term] += 1

        self.avgdl = sum(self.doc_lens) / max(1, self.N)
        self.idf = {
            term: math.log(1.0 + (self.N - doc_freq + 0.5) / (doc_freq + 0.5))
            for term, doc_freq in df.items()
        }

    def score_query(self, query: str) -> List[Tuple[int, float]]:
        """Score all documents containing at least one query term."""
        scores: Dict[int, float] = defaultdict(float)
        q_terms = tokenize(query)

        for term in q_terms:
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for doc_id, tf in self.postings[term]:
                dl = self.doc_lens[doc_id]
                norm = 1.0 - self.b + self.b * (dl / max(1e-9, self.avgdl))
                tf_component = (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
                scores[doc_id] += idf * tf_component

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[int, float, str]]:
        ranked = self.score_query(query)[:top_k]
        return [(doc_id, score, self.docs[doc_id]) for doc_id, score in ranked]


if __name__ == "__main__":
    corpus = [
        "Runbook: Error ERR-4092 indicates CUDA out-of-memory during gradient accumulation.",
        "Runbook: Error ERR-5011 indicates NCCL all-reduce timeout across InfiniBand nodes.",
        "Guide: How to reduce GPU memory footprint using activation checkpointing.",
        "FAQ: Resetting your workspace password and two-factor authentication.",
        "Catalog: Replacement cooling fan SKU-991A for 4U GPU chassis.",
    ]
    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.fit(corpus)

    for q in ["ERR-4092", "reduce GPU memory", "SKU-991A"]:
        print(f"\nQuery: {q!r}")
        for doc_id, score, text in bm25.search(q, top_k=2):
            print(f"  doc={doc_id} score={score:.4f} | {text}")
