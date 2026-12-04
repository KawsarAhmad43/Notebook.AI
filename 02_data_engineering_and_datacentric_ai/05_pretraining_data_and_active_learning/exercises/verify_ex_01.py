"""Verification script for Exercise 02.5.1."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ex_01_minhash_lsh import compute_minhash, entropy_uncertainty, lsh_dedup_indices, word_shingles


def test_minhash_lsh_and_entropy() -> None:
    s1 = word_shingles("the quick brown fox jumps over the lazy dog today", k=3)
    s2 = word_shingles("the quick brown fox jumps over the lazy dog tomorrow", k=3)
    s3 = word_shingles("quantum mechanics describes subatomic particle behavior in physics", k=3)
    assert len(s1) == 8
    assert len(s1 & s2) / len(s1 | s2) >= 0.70
    assert len(s1 & s3) == 0

    sig1 = compute_minhash(s1, [(3, 7), (11, 19)])
    assert len(sig1) == 2

    # Build 200 docs: 150 unique + 50 near-duplicates (>88% Jaccard)
    rng = random.Random(7)
    vocab = [f"w{i}" for i in range(400)]
    docs = [" ".join(rng.choice(vocab) for _ in range(40)) for _ in range(150)]
    for i in range(50):
        words = docs[i].split()
        words[-1] = "clone_marker"
        docs.append(" ".join(words))

    kept = lsh_dedup_indices(docs, num_bands=16, rows_per_band=8, jaccard_threshold=0.85)
    assert len(kept) <= 155, f"Expected near-duplicates removed (~150 kept), got {len(kept)}"
    assert len(kept) >= 145, f"Too many unique docs removed! Got {len(kept)}"

    assert abs(entropy_uncertainty(0.5) - 1.0) < 1e-9
    assert entropy_uncertainty(0.99) < 0.1

    print("PASS: All 02.05 MinHash LSH and Active Learning checks passed!")


if __name__ == "__main__":
    test_minhash_lsh_and_entropy()
