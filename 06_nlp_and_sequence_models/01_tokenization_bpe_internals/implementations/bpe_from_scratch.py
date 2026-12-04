"""From-scratch Byte-Level BPE (Byte-Pair Encoding) Tokenizer.

Zero external dependencies. Implements:
- UTF-8 byte-level base vocabulary (IDs 0..255) -> zero <UNK> tokens ever.
- Iterative pair-frequency counting and merge training.
- Deterministic encoding using learned merge priority ranks.
- Lossless UTF-8 decoding with replacement fallback only if truncated.
- Special token registration and boundary-safe encoding.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Dict, List, Optional, Tuple


def get_pair_counts(sequences: List[List[int]]) -> Counter[Tuple[int, int]]:
    """Count adjacent token-ID pairs across all sequences."""
    counts: Counter[Tuple[int, int]] = Counter()
    for seq in sequences:
        for i in range(len(seq) - 1):
            counts[(seq[i], seq[i + 1])] += 1
    return counts


def merge_pair(
    sequences: List[List[int]], pair: Tuple[int, int], new_id: int
) -> List[List[int]]:
    """Replace every non-overlapping occurrence of `pair` with `new_id`."""
    p0, p1 = pair
    updated: List[List[int]] = []
    for seq in sequences:
        out: List[int] = []
        i = 0
        n = len(seq)
        while i < n:
            if i + 1 < n and seq[i] == p0 and seq[i + 1] == p1:
                out.append(new_id)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        updated.append(out)
    return updated


class ByteLevelBPE:
    """Minimal Byte-Level BPE tokenizer modeled after GPT-2/GPT-4 mechanics."""

    # Simplified pre-tokenization pattern: keeps leading spaces attached to words,
    # separates digits and punctuation so merges don't cross word boundaries.
    PRETOKEN_PATTERN = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""",
        re.UNICODE,
    )

    def __init__(self) -> None:
        # Base vocab: 256 raw byte values
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Ordered merges: (id_a, id_b) -> new_id
        self.merges: Dict[Tuple[int, int], int] = {}
        # Special tokens: string -> id (assigned after merges)
        self.special_tokens: Dict[str, int] = {}
        self.inverse_special_tokens: Dict[int, str] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    def register_special_tokens(self, tokens: List[str]) -> None:
        """Register special tokens (e.g. <|endoftext|>, <|im_start|>) after training."""
        next_id = len(self.vocab) + len(self.special_tokens)
        for tok in tokens:
            if tok not in self.special_tokens:
                self.special_tokens[tok] = next_id
                self.inverse_special_tokens[next_id] = tok
                next_id += 1

    def train(self, text: str, target_vocab_size: int, verbose: bool = False) -> None:
        """Learn BPE merges from raw text until vocab reaches target_vocab_size."""
        if target_vocab_size < 256:
            raise ValueError("target_vocab_size must be at least 256 (byte base).")

        num_merges = target_vocab_size - 256
        chunks = self.PRETOKEN_PATTERN.findall(text)
        sequences: List[List[int]] = [list(c.encode("utf-8")) for c in chunks]

        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}

        for step in range(num_merges):
            counts = get_pair_counts(sequences)
            if not counts:
                break
            # Deterministic tie-breaking: highest count, then lexicographically smallest pair
            best_pair, best_count = min(
                counts.items(), key=lambda kv: (-kv[1], kv[0])
            )
            if best_count < 2:
                # Merging pairs that appear only once adds vocab bloat without compression
                break

            new_id = 256 + step
            sequences = merge_pair(sequences, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            if verbose and (step < 5 or (step + 1) % 50 == 0):
                piece = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"merge {step + 1:3d}: {best_pair} -> {new_id} "
                    f"(count={best_count}, piece={piece!r})"
                )

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        """Encode a single pre-tokenized byte chunk using learned merge priorities."""
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            # Find the adjacent pair with the lowest merge rank (earliest learned)
            best_pair: Optional[Tuple[int, int]] = None
            best_rank = float("inf")
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = self.merges[best_pair]
            ids = merge_pair([ids], best_pair, new_id)[0]
        return ids

    def encode_ordinary(self, text: str) -> List[int]:
        """Encode text ignoring any special token strings."""
        ids: List[int] = []
        for chunk in self.PRETOKEN_PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def encode(self, text: str) -> List[int]:
        """Encode text while preserving registered special tokens as atomic IDs."""
        if not self.special_tokens:
            return self.encode_ordinary(text)

        special_pattern = "(" + "|".join(re.escape(k) for k in self.special_tokens) + ")"
        parts = re.split(special_pattern, text)
        ids: List[int] = []
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back into a UTF-8 string losslessly."""
        byte_parts: List[bytes] = []
        for idx in ids:
            if idx in self.vocab:
                byte_parts.append(self.vocab[idx])
            elif idx in self.inverse_special_tokens:
                byte_parts.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"Unknown token ID: {idx}")
        return b"".join(byte_parts).decode("utf-8", errors="replace")


def compression_ratio(text: str, token_ids: List[int]) -> float:
    """Compute bytes-per-token compression ratio."""
    num_bytes = len(text.encode("utf-8"))
    return num_bytes / max(1, len(token_ids))


if __name__ == "__main__":
    corpus = (
        "def attention(q, k, v):\n"
        "    return softmax(q @ k.T) @ v\n"
        "def softmax(x):\n"
        "    return exp(x) / sum(exp(x))\n"
    ) * 15

    tok = ByteLevelBPE()
    tok.train(corpus, target_vocab_size=300, verbose=True)
    tok.register_special_tokens(["<|im_start|>", "<|im_end|>"])

    samples = [
        "<|im_start|>def attention(q, k, v): return q @ k.T<|im_end|>",
        "Emojis & math: 🚀🔥 ∑(x_i^2) != 0",
        "Bengali UTF-8: বাংলা ভাষা ও এআই ইঞ্জিনিয়ারিং",
    ]
    for s in samples:
        ids = tok.encode(s)
        decoded = tok.decode(ids)
        ratio = compression_ratio(s, ids)
        assert decoded == s, f"Round-trip mismatch: {decoded!r} != {s!r}"
        print(
            f"\nSample: {s}\n"
            f"  bytes={len(s.encode('utf-8'))}, tokens={len(ids)}, "
            f"compression={ratio:.2f}x, lossless=True"
        )
