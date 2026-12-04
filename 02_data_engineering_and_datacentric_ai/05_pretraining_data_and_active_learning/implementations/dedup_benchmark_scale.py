"""Scale Benchmark: MinHash LSH Deduplication over 10,000 Noisy Documents.

Demonstrates O(N) scaling vs O(N^2) = 50,000,000 pairwise comparisons.
"""

from __future__ import annotations

import random
import time

from minhash_lsh_active_learning import lsh_deduplicate


def generate_noisy_corpus(num_unique: int = 7500, num_near_dups: int = 2500, seed: int = 42) -> list[str]:
    """Create 10,000 documents where 2,500 are >85% Jaccard near-duplicates."""
    rng = random.Random(seed)
    vocab = [f"tok{i}" for i in range(600)]
    docs: list[str] = []

    for _ in range(num_unique):
        words = [rng.choice(vocab) for _ in range(45)]
        docs.append(" ".join(words))

    # Create near-duplicates by mutating only 1 word out of 45 (>90% Jaccard!)
    for idx in range(num_near_dups):
        base_words = docs[idx].split()
        base_words[-1] = "edited_footer_token"
        docs.append(" ".join(base_words))

    rng.shuffle(docs)
    return docs


def main() -> None:
    docs = generate_noisy_corpus()
    n = len(docs)
    total_pairs = n * (n - 1) // 2

    t0 = time.perf_counter()
    kept, candidates_checked = lsh_deduplicate(
        docs,
        num_bands=16,
        rows_per_band=8,
        jaccard_threshold=0.85,
        shingle_k=3,
    )
    dt = time.perf_counter() - t0

    removed = n - len(kept)
    print(f"Corpus size          : {n:,} docs")
    print(f"O(N^2) total pairs   : {total_pairs:,}")
    print(f"LSH candidate pairs  : {candidates_checked:,} ({candidates_checked / total_pairs:.4%} of O(N^2))")
    print(f"Near-dups removed    : {removed:,} (kept {len(kept):,} unique docs)")
    print(f"Runtime (pure Python): {dt:.2f}s")


if __name__ == "__main__":
    main()
