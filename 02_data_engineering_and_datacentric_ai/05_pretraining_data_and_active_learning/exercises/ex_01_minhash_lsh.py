"""Exercise 02.5.1: MinHash LSH Near-Duplicate Detector & Entropy Sampler.

Run verification:
    python verify_ex_01.py
"""

from __future__ import annotations

import hashlib
import math
import random
import re


_PRIME = (1 << 61) - 1


def word_shingles(text: str, k: int = 3) -> set[int]:
    """Convert lowercase alphanumeric tokens into a set of hashed k-word shingles.

    TODO 1:
        - Extract lowercase words via `re.findall(r"\\w+", text.lower())`.
        - Build overlapping `k`-word phrases (`" ".join(tokens[i:i+k])`).
        - Hash each phrase into a 60-bit integer (e.g., `blake2b` digest -> `int`).
        - If `len(tokens) < k`, hash the whole joined string as a single shingle.
    """
    raise NotImplementedError("Complete TODO 1 in word_shingles")


def compute_minhash(shingles: set[int], coeffs: list[tuple[int, int]]) -> list[int]:
    """Compute a MinHash signature given universal hash coefficients (a, b).

    TODO 2:
        For each `(a, b)` in `coeffs`, compute `min((a * x + b) % _PRIME for x in shingles)`.
        Return the list of minimum hash values.
    """
    raise NotImplementedError("Complete TODO 2 in compute_minhash")


def lsh_dedup_indices(
    docs: list[str],
    num_bands: int = 16,
    rows_per_band: int = 8,
    jaccard_threshold: float = 0.85,
) -> list[int]:
    """Return sorted indices of unique documents after MinHash LSH deduplication.

    TODO 3:
        1. Generate `num_bands * rows_per_band` deterministic `(a, b)` coefficients.
        2. Shingle and MinHash every document.
        3. Bucket documents by `(band_id, tuple(sig_slice))`.
        4. For each candidate pair `(i, j)` with `i < j` that collides in >= 1 band,
           compute exact `len(s_i & s_j) / len(s_i | s_j)`. If `>= jaccard_threshold`,
           mark `j` as dropped.
        5. Return `[i for i in range(len(docs)) if i not in dropped]`.
    """
    raise NotImplementedError("Complete TODO 3 in lsh_dedup_indices")


def entropy_uncertainty(p: float) -> float:
    """Compute binary Shannon entropy H(p) = -(p*log2(p) + (1-p)*log2(1-p)).

    TODO 4:
        Clamp `p` to `[1e-12, 1 - 1e-12]` to avoid `log2(0)` and return H(p).
    """
    raise NotImplementedError("Complete TODO 4 in entropy_uncertainty")
