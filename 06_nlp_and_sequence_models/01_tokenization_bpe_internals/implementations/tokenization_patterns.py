"""Production tokenization patterns and failure-mode demonstrations.

Covers:
1. Trailing whitespace bug in prompt templates.
2. BPE vs WordPiece vs Unigram scoring rules side by side.
3. Optional tiktoken inspection when tiktoken is installed.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from bpe_from_scratch import ByteLevelBPE


def demonstrate_trailing_whitespace_bug() -> None:
    """Show how a trailing space in a prompt template alters token boundaries."""
    corpus = (
        "Answer: Paris\nAnswer: London\nAnswer: Berlin\n"
        "The capital is Paris. The capital is London.\n"
    ) * 20
    tok = ByteLevelBPE()
    tok.train(corpus, target_vocab_size=290)

    # Notice: during training, leading spaces attach to words (" Paris").
    # If the prompt ends with a trailing space ("Answer: "), the model sees
    # tokens for "Answer:" and " " separately, forcing it to predict "Paris"
    # without its leading space — an out-of-distribution boundary!
    prompt_with_space = "Answer: "
    prompt_clean = "Answer:"
    full_text = "Answer: Paris"

    ids_full = tok.encode(full_text)
    ids_with_space = tok.encode(prompt_with_space)
    ids_clean = tok.encode(prompt_clean)

    print("=== Trailing Whitespace Sensitivity ===")
    print(f"Full text tokens     {full_text!r:18s} -> {ids_full}")
    print(f"Prompt with space    {prompt_with_space!r:18s} -> {ids_with_space}")
    print(f"Clean prompt         {prompt_clean!r:18s} -> {ids_clean}")
    print(
        "Prefix match with full_text? "
        f"with_space={ids_full[:len(ids_with_space)] == ids_with_space}, "
        f"clean={ids_full[:len(ids_clean)] == ids_clean}"
    )


def wordpiece_pair_score(
    pair_count: int, count_a: int, count_b: int
) -> float:
    """WordPiece score: P(ab) / (P(a) * P(b)) ~ count(ab) / (count(a) * count(b)).

    Unlike BPE (which picks the most frequent pair), WordPiece picks the pair
    whose joint occurrence is most surprising relative to individual frequencies.
    """
    return pair_count / max(1, count_a * count_b)


def unigram_viterbi_segment(
    word: str, log_probs: Dict[str, float]
) -> Tuple[List[str], float]:
    """SentencePiece Unigram decoding via Viterbi max-probability segmentation.

    Given subword log-probabilities, finds the exact segmentation maximizing
    sum(log P(subword_i)).
    """
    n = len(word)
    best_score = [-math.inf] * (n + 1)
    best_back = [0] * (n + 1)
    best_score[0] = 0.0

    for end in range(1, n + 1):
        for start in range(end):
            piece = word[start:end]
            if piece in log_probs:
                candidate = best_score[start] + log_probs[piece]
                if candidate > best_score[end]:
                    best_score[end] = candidate
                    best_back[end] = start

    if best_score[n] == -math.inf:
        return list(word), -math.inf

    segments: List[str] = []
    idx = n
    while idx > 0:
        prev = best_back[idx]
        segments.append(word[prev:idx])
        idx = prev
    segments.reverse()
    return segments, best_score[n]


def compare_algorithms() -> None:
    print("\n=== BPE vs WordPiece vs Unigram ===")
    # BPE vs WordPiece pair choice on a toy example:
    # Suppose 'e'+'s' occurs 100 times, but 'e' occurs 1000 and 's' occurs 800.
    # Suppose 'q'+'u' occurs 20 times, and 'q' occurs 21 and 'u' occurs 50.
    bpe_es, bpe_qu = 100, 20
    wp_es = wordpiece_pair_score(100, 1000, 800)
    wp_qu = wordpiece_pair_score(20, 21, 50)
    print(f"BPE picks frequent pair: ('e','s')={bpe_es} > ('q','u')={bpe_qu}")
    print(f"WordPiece picks PMI pair: ('q','u')={wp_qu:.5f} > ('e','s')={wp_es:.5f}")

    # Unigram Viterbi segmentation
    unigram_vocab = {
        "un": -1.5,
        "believ": -2.2,
        "able": -1.4,
        "unbeliev": -4.5,
        "u": -4.0,
        "n": -3.5,
    }
    segs, score = unigram_viterbi_segment("unbelievable"[:10], unigram_vocab)
    print(f"Unigram Viterbi on 'unbelievab': {segs} (logP={score:.2f})")


def optional_tiktoken_check() -> None:
    """Inspect OpenAI cl100k_base behavior if tiktoken is installed."""
    try:
        import tiktoken  # type: ignore
    except ImportError:
        print("\n[info] tiktoken not installed; skipping production tiktoken check.")
        return

    enc = tiktoken.get_encoding("cl100k_base")
    for text in ["strawberry", "Answer: ", "Answer: 42"]:
        toks = [enc.decode_single_token_bytes(t) for t in enc.encode(text)]
        print(f"tiktoken {text!r:14s} -> {toks}")


if __name__ == "__main__":
    demonstrate_trailing_whitespace_bug()
    compare_algorithms()
    optional_tiktoken_check()
