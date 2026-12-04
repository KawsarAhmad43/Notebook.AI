"""Exercise 06.1.1: Build a Byte-Level BPE Tokenizer from scratch.

Goal:
    Implement `count_pairs`, `apply_merge`, and `MiniByteBPE` (`train`, `encode`,
    `decode`) so that any UTF-8 string—including Python code, emojis, and Bengali
    text—round-trips losslessly with zero <UNK> tokens.

Run verification:
    python verify_ex_01.py
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple


def count_pairs(sequences: List[List[int]]) -> Counter[Tuple[int, int]]:
    """Count frequency of every adjacent (id_a, id_b) pair across sequences.

    Example:
        sequences = [[1, 2, 1, 2], [2, 3]]
        -> Counter({(1, 2): 2, (2, 1): 1, (2, 3): 1})
    """
    # TODO: Iterate over each sequence and increment counts for (seq[i], seq[i+1]).
    # Hint: Use `counts[(seq[i], seq[i + 1])] += 1` for i in range(len(seq) - 1).
    raise NotImplementedError("Implement count_pairs")


def apply_merge(
    sequences: List[List[int]], pair: Tuple[int, int], new_id: int
) -> List[List[int]]:
    """Replace all non-overlapping occurrences of `pair` with `new_id`.

    Example:
        sequences = [[1, 1, 1, 2]]
        pair = (1, 1), new_id = 256
        -> [[256, 1, 2]]  (greedy left-to-right non-overlapping)
    """
    # TODO: Walk each sequence left-to-right with an index `i`.
    # If `i + 1 < len(seq)` and `(seq[i], seq[i + 1]) == pair`, append `new_id`
    # and advance `i += 2`. Otherwise append `seq[i]` and advance `i += 1`.
    raise NotImplementedError("Implement apply_merge")


class MiniByteBPE:
    def __init__(self) -> None:
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: Dict[Tuple[int, int], int] = {}

    def train(self, text: str, target_vocab_size: int) -> None:
        """Train BPE merges on `text` until len(self.vocab) == target_vocab_size."""
        if target_vocab_size < 256:
            raise ValueError("target_vocab_size must be >= 256")

        # TODO:
        # 1. Convert `text` to UTF-8 bytes as a list of ints: [list(text.encode("utf-8"))].
        #    (Or split on whitespace first so merges don't cross spaces.)
        # 2. Loop `num_merges = target_vocab_size - 256` times:
        #    - Call `count_pairs(sequences)`
        #    - If empty, break
        #    - Pick `best_pair` with highest count (break ties deterministically)
        #    - Assign `new_id = 256 + step`
        #    - Update `sequences = apply_merge(sequences, best_pair, new_id)`
        #    - Record `self.merges[best_pair] = new_id`
        #    - Record `self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]`
        raise NotImplementedError("Implement MiniByteBPE.train")

    def encode(self, text: str) -> List[int]:
        """Encode `text` into token IDs using learned merge priorities."""
        # TODO:
        # 1. Start with `ids = list(text.encode("utf-8"))`.
        # 2. While len(ids) >= 2:
        #    - Scan adjacent pairs `(ids[i], ids[i+1])` that exist in `self.merges`.
        #    - Find the pair with the *lowest* `self.merges[pair]` (earliest learned merge).
        #    - If none found, break.
        #    - Replace it via `apply_merge([ids], best_pair, self.merges[best_pair])[0]`.
        # 3. Return `ids`.
        raise NotImplementedError("Implement MiniByteBPE.encode")

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back into a UTF-8 string."""
        # TODO:
        # 1. Concatenate `self.vocab[idx]` for each `idx` in `ids`.
        # 2. Decode the combined `bytes` object using `.decode("utf-8", errors="replace")`.
        raise NotImplementedError("Implement MiniByteBPE.decode")
