"""From-scratch Pretraining Data Curation, MinHash LSH & Active Learning (pure Python).

Implements:
1. Heuristic quality filtering & regex PII scrubbing.
2. Shingling + MinHash signatures + LSH Banding (O(N) near-duplicate detection).
3. Active Learning uncertainty sampling via Shannon entropy.
"""

from __future__ import annotations

import hashlib
import math
import random
import re

# Large Mersenne prime for universal hashing: (a * x + b) % PRIME
_PRIME = (1 << 61) - 1
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def quality_filter_and_scrub_pii(text: str, min_words: int = 8) -> str | None:
    """Drop low-quality text and scrub email/IP PII."""
    words = text.split()
    if len(words) < min_words:
        return None
    avg_len = sum(len(w) for w in words) / len(words)
    if avg_len > 20.0:  # likely minified code / base64 blob
        return None
    cleaned = _EMAIL_RE.sub("<EMAIL>", text)
    cleaned = _IP_RE.sub("<IP>", cleaned)
    return cleaned


def word_shingles(text: str, k: int = 3) -> set[int]:
    """Convert text into a set of hashed k-word shingles."""
    tokens = re.findall(r"\w+", text.lower())
    if len(tokens) < k:
        return {int.from_bytes(hashlib.blake2b(" ".join(tokens).encode(), digest_size=8).digest(), "little")}
    shingles: set[int] = set()
    for i in range(len(tokens) - k + 1):
        gram = " ".join(tokens[i : i + k])
        h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "little") & ((1 << 60) - 1)
        shingles.add(h)
    return shingles


def make_hash_coeffs(num_perm: int, seed: int = 42) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    return [(rng.randrange(1, _PRIME), rng.randrange(0, _PRIME)) for _ in range(num_perm)]


def compute_minhash_signature(shingles: set[int], coeffs: list[tuple[int, int]]) -> list[int]:
    """Compute K-element MinHash signature for a shingle set."""
    sig: list[int] = []
    for a, b in coeffs:
        min_h = _PRIME
        for x in shingles:
            hx = (a * x + b) % _PRIME
            if hx < min_h:
                min_h = hx
        sig.append(min_h)
    return sig


def jaccard_similarity(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def lsh_deduplicate(
    docs: list[str],
    num_bands: int = 16,
    rows_per_band: int = 8,
    jaccard_threshold: float = 0.85,
    shingle_k: int = 3,
) -> tuple[list[int], int]:
    """Deduplicate documents via MinHash + LSH banding.

    Returns:
        (kept_doc_indices, num_candidate_pairs_checked)
    """
    num_perm = num_bands * rows_per_band
    coeffs = make_hash_coeffs(num_perm)

    shingle_sets = [word_shingles(d, k=shingle_k) for d in docs]
    signatures = [compute_minhash_signature(s, coeffs) for s in shingle_sets]

    # LSH Bucketing
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for doc_id, sig in enumerate(signatures):
        for b in range(num_bands):
            start = b * rows_per_band
            band_key = (b, tuple(sig[start : start + rows_per_band]))
            buckets.setdefault(band_key, []).append(doc_id)

    # Collect unique candidate pairs (i < j)
    candidates: set[tuple[int, int]] = set()
    for doc_ids in buckets.values():
        if len(doc_ids) > 1:
            for i_pos in range(len(doc_ids)):
                for j_pos in range(i_pos + 1, len(doc_ids)):
                    i, j = doc_ids[i_pos], doc_ids[j_pos]
                    if i > j:
                        i, j = j, i
                    candidates.add((i, j))

    # Verify exact Jaccard on candidates and mark higher-index duplicate for removal
    dropped: set[int] = set()
    for i, j in sorted(candidates):
        if i in dropped or j in dropped:
            continue
        if jaccard_similarity(shingle_sets[i], shingle_sets[j]) >= jaccard_threshold:
            dropped.add(j)

    kept = [idx for idx in range(len(docs)) if idx not in dropped]
    return kept, len(candidates)


def binary_entropy(p: float) -> float:
    """Shannon entropy H(p) in bits for Active Learning uncertainty sampling."""
    p = max(1e-12, min(1.0 - 1e-12, p))
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def active_learning_select(unlabeled_probs: list[float], budget: int) -> list[int]:
    """Select top-`budget` indices with highest prediction entropy."""
    scored = sorted(
        ((binary_entropy(p), idx) for idx, p in enumerate(unlabeled_probs)),
        reverse=True,
    )
    return [idx for _, idx in scored[:budget]]


def main() -> None:
    raw_docs = [
        "Breaking news: AI systems learn faster with clean deduplicated web text. Contact admin@example.com for info.",
        "Breaking news: AI systems learn faster with clean deduplicated web text. Contact admin@example.com for details.",
        "Buy cheap watches now!",  # too short -> filtered
        "Server logs from 192.168.1.42 show stable GPU throughput during distributed pretraining runs across eight nodes.",
    ]
    clean_docs = [c for d in raw_docs if (c := quality_filter_and_scrub_pii(d)) is not None]
    print(f"After quality+PII filter: {len(clean_docs)}/{len(raw_docs)} kept")
    print("Scrubbed sample:", clean_docs[0])

    kept, cands = lsh_deduplicate(clean_docs, jaccard_threshold=0.75)
    print(f"After MinHash LSH dedup: {len(kept)}/{len(clean_docs)} unique docs (checked {cands} candidate pair(s))")

    # Active learning demo
    probs = [0.99, 0.51, 0.02, 0.48, 0.85]
    top2 = active_learning_select(probs, budget=2)
    print(f"Active Learning top-2 uncertain indices for probs={probs}: {top2}")


if __name__ == "__main__":
    main()
