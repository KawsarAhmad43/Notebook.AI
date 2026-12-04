"""
Verification Suite for Exercise 10.1.1: SFT Label Masking & Sequence Packing
Run: python exercises/verify_ex_01.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exercises.ex_01_sft_masker import (  # noqa: E402
    build_packed_causal_mask,
    build_sft_labels,
)
from implementations.sft_masking_and_packing import (  # noqa: E402
    IGNORE_INDEX,
    SimpleWordTokenizer,
    cross_entropy_loss_and_grad,
)


def test_single_turn_masking_and_eos() -> None:
    tok = SimpleWordTokenizer()
    convo = [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Say hi"},
        {"role": "assistant", "content": "Hi there"},
    ]
    input_ids, labels = build_sft_labels(convo, tok)
    assert len(input_ids) == len(labels), "input_ids and labels length mismatch"

    im_end_id = tok.token_to_id["<|im_end|>"]
    eos_id = tok.eos_id

    # Last two tokens must be <|im_end|> and <eos> and MUST NOT be masked
    assert input_ids[-2:] == [im_end_id, eos_id], f"Expected [<|im_end|>, <eos>], got {input_ids[-2:]}"
    assert labels[-2:] == [im_end_id, eos_id], "EOS or <|im_end|> was masked out! Model will ramble forever."

    # All tokens before "Hi" must be masked (-100)
    hi_id = tok.token_to_id["Hi"]
    hi_idx = input_ids.index(hi_id)
    assert all(l == IGNORE_INDEX for l in labels[:hi_idx]), "Prompt/header tokens leaked into loss!"
    assert labels[hi_idx:] == input_ids[hi_idx:], "Assistant tokens were unexpectedly masked!"
    print("[PASS] test_single_turn_masking_and_eos")


def test_multi_turn_zero_prompt_gradient() -> None:
    tok = SimpleWordTokenizer()
    convo = [
        {"role": "user", "content": "One plus one"},
        {"role": "assistant", "content": "Two"},
        {"role": "user", "content": "Plus one more"},
        {"role": "assistant", "content": "Three"},
    ]
    input_ids, labels = build_sft_labels(convo, tok)
    vocab = tok.vocab_size
    logits = [[0.05 * ((t + v) % 7) for v in range(vocab)] for t in range(len(input_ids))]
    loss, grads = cross_entropy_loss_and_grad(logits, labels)

    assert loss > 0.0, "Loss should be positive on non-trivial logits"
    for t in range(len(input_ids) - 1):
        grad_sum = sum(abs(g) for g in grads[t])
        if labels[t + 1] == IGNORE_INDEX:
            assert grad_sum == 0.0, f"Non-zero gradient {grad_sum} at masked position t={t}"
        else:
            assert grad_sum > 0.0, f"Expected non-zero gradient at assistant position t={t}"
    print("[PASS] test_multi_turn_zero_prompt_gradient")


def test_packed_causal_mask() -> None:
    doc_ids = [0, 0, 1, 1, 1, -1]
    mask = build_packed_causal_mask(doc_ids)
    expected = [
        [1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0],
    ]
    assert mask == expected, f"Mask mismatch:\nGot:      {mask}\nExpected: {expected}"
    print("[PASS] test_packed_causal_mask")


if __name__ == "__main__":
    test_single_turn_masking_and_eos()
    test_multi_turn_zero_prompt_gradient()
    test_packed_causal_mask()
    print("\nAll 10.01 verification checks passed!")
