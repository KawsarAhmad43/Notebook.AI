"""Exercise 06.2.1: Implement BM25 from scratch and compare exact-code vs semantic recall.

Goal:
    1. Implement `compute_idf`, `bm25_term_score`, and `BM25Index`.
    2. Run the comparison between BM25 and a dense Bi-Encoder on exact-code
       queries ("ERR-4092", "SKU-991A") vs semantic synonym queries ("out of VRAM").

Run verification:
    python verify_ex_01.py
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Dict, List, Tuple


TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def compute_idf(num_docs: int, doc_freq: int) -> float:
    """Compute smoothed Robertson-Sparck Jones IDF:
    log(1 + (N - df + 0.5) / (df + 0.5))
    """
    # TODO: Implement the formula above using math.log.
    raise NotImplementedError("Implement compute_idf")


def bm25_term_score(
    tf: int,
    doc_len: int,
    avgdl: float,
    idf: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Compute BM25 score contribution for a single term in a document:
    idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / avgdl)))
    """
    # TODO: Implement the BM25 term score formula.
    # Hint: Guard against avgdl == 0.0 by using max(1e-9, avgdl).
    raise NotImplementedError("Implement bm25_term_score")


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_lens: List[int] = []
        self.avgdl: float = 0.0
        self.idf: Dict[str, float] = {}
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    def fit(self, documents: List[str]) -> None:
        """Index `documents` into `self.postings`, `self.doc_lens`, `self.avgdl`, and `self.idf`."""
        # TODO:
        # 1. Reset self.doc_lens and self.postings.
        # 2. For each doc_id, doc in enumerate(documents):
        #    - tokens = tokenize(doc)
        #    - append len(tokens) to self.doc_lens
        #    - count term frequencies with Counter(tokens)
        #    - for term, freq in tf.items(): append (doc_id, freq) to self.postings[term]
        #      and increment df[term] += 1.
        # 3. Compute self.avgdl = sum(self.doc_lens) / max(1, len(documents)).
        # 4. Compute self.idf[term] = compute_idf(len(documents), df[term]).
        raise NotImplementedError("Implement BM25Index.fit")

    def search(self, query: str, top_k: int = 3) -> List[Tuple[int, float]]:
        """Return top_k (doc_id, score) pairs sorted by descending BM25 score."""
        # TODO:
        # 1. Tokenize `query`.
        # 2. Accumulate `scores[doc_id] += bm25_term_score(...)` for each posting of each query term.
        # 3. Return `sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]`.
        raise NotImplementedError("Implement BM25Index.search")
