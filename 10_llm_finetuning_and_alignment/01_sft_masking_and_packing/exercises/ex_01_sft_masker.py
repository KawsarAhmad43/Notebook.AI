"""
Exercise 10.1.1: Multi-Turn SFT Label Masker & Block-Diagonal Packing Mask
-------------------------------------------------------------------------
Your task:
1. Complete `build_sft_labels(messages, tokenizer)` so that:
   - System and user turns (including `<|im_start|>`, role, content, `<|im_end|>`)
     have label `-100`.
   - Assistant turn header (`<|im_start|>`, `assistant`) has label `-100`.
   - Assistant response tokens AND `<|im_end|>` AND `<eos>` keep their token IDs
     as labels (never mask out EOS!).
2. Complete `build_packed_causal_mask(doc_ids)` so that:
   - Padding positions (`doc_ids[i] == -1`) cannot attend to anything (all 0s).
   - Valid token `i` can attend to token `j` if and only if `doc_ids[i] == doc_ids[j]`
     and `j <= i` (causal + same document).
3. Run `python exercises/verify_ex_01.py` to verify all assertions, including
   zero gradient on prompt tokens.

Hints:
- Look at `implementations/sft_masking_and_packing.py` if you get stuck on
  how `SimpleWordTokenizer` encodes tokens.
- Remember: in causal LM training, `logits[t]` predicts `labels[t + 1]`.
  If `labels[t + 1] == -100`, `grad_logits[t]` must be identically zero.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Sequence, Tuple

# Allow importing from sibling `implementations/`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from implementations.sft_masking_and_packing import (  # noqa: E402
    IGNORE_INDEX,
    SimpleWordTokenizer,
)


def build_sft_labels(
    messages: Sequence[Dict[str, str]],
    tokenizer: SimpleWordTokenizer,
) -> Tuple[List[int], List[int]]:
    """
    Format a multi-turn conversation in ChatML and return (input_ids, labels).

    Worked example (1-turn):
      messages = [
          {"role": "user", "content": "Hi"},
          {"role": "assistant", "content": "Hello"},
      ]
      tokens:  <|im_start|> user Hi <|im_end|> <|im_start|> assistant Hello <|im_end|> <eos>
      labels:      -100     -100 -100  -100        -100      -100    id(Hello) id(im_end) id(eos)
    """
    input_ids: List[int] = []
    labels: List[int] = []

    im_start = tokenizer.encode_tokens(["<|im_start|>"])[0]
    im_end = tokenizer.encode_tokens(["<|im_end|>"])[0]
    eos_id = tokenizer.eos_id

    for msg in messages:
        role = msg["role"]
        role_id = tokenizer.encode_tokens([role])[0]
        content_ids = tokenizer.encode_text(msg["content"])

        # TODO 1: Append [im_start, role_id] to `input_ids` and mask them in `labels`
        # Hint: use IGNORE_INDEX (-100) for header tokens.
        raise NotImplementedError("TODO 1: implement header masking")

        # TODO 2: If role == "assistant", append content_ids + [im_end, eos_id]
        # to BOTH `input_ids` and `labels`.
        # Otherwise, append content_ids + [im_end] to `input_ids` and mask
        # them with IGNORE_INDEX in `labels`.
        raise NotImplementedError("TODO 2: implement turn body & EOS preservation")

    return input_ids, labels


def build_packed_causal_mask(doc_ids: Sequence[int]) -> List[List[int]]:
    """
    Given `doc_ids` of length L (where -1 marks padding and 0, 1, ... mark
    distinct packed documents), return an L x L binary attention mask `mask`
    where `mask[i][j] == 1` iff token `i` may attend to token `j`.

    Worked example:
      doc_ids = [0, 0, 1, -1]
      mask = [
        [1, 0, 0, 0],  # doc 0, pos 0
        [1, 1, 0, 0],  # doc 0, pos 1
        [0, 0, 1, 0],  # doc 1, pos 0 (cannot see doc 0!)
        [0, 0, 0, 0],  # padding
      ]
    """
    seq_len = len(doc_ids)
    mask = [[0] * seq_len for _ in range(seq_len)]

    # TODO 3: Populate `mask[i][j] = 1` when `doc_ids[i] != -1`,
    # `doc_ids[j] == doc_ids[i]`, and `j <= i`.
    raise NotImplementedError("TODO 3: implement block-diagonal causal mask")

    return mask
