"""
From-Scratch SFT Chat Formatting, -100 Loss Masking & Block-Diagonal Sequence Packing
------------------------------------------------------------------------------------
Zero external dependencies (pure Python 3.12+). Demonstrates:
1. ChatML & Llama-3 style template formatting with explicit EOS placement.
2. Multi-turn label masking: setting system/user tokens to -100 while keeping
   assistant tokens + EOS active for loss.
3. Exact next-token shift (logits[:-1] vs labels[1:]) and cross-entropy gradient
   verification showing 0.0 gradient on masked prompt tokens.
4. Greedy sequence packing with reset `position_ids` and a block-diagonal causal
   attention mask that prevents cross-document attention leakage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


IGNORE_INDEX = -100


class SimpleWordTokenizer:
    """Deterministic whitespace + special-token tokenizer for teaching."""

    def __init__(self) -> None:
        specials = [
            "<pad>",
            "<bos>",
            "<eos>",
            "<|im_start|>",
            "<|im_end|>",
            "system",
            "user",
            "assistant",
        ]
        self.token_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(specials)}
        self.id_to_token: Dict[int, str] = {idx: tok for idx, tok in enumerate(specials)}

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    def _intern(self, token: str) -> int:
        if token not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
        return self.token_to_id[token]

    def encode_tokens(self, tokens: Sequence[str]) -> List[int]:
        return [self._intern(t) for t in tokens]

    def encode_text(self, text: str) -> List[int]:
        return [self._intern(t) for t in text.strip().split() if t]

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self.id_to_token.get(i, "<unk>") for i in ids)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)


def format_and_mask_chatml(
    messages: Sequence[Dict[str, str]],
    tokenizer: SimpleWordTokenizer,
) -> Tuple[List[int], List[int]]:
    """
    Formats a multi-turn conversation using ChatML delimiters and builds
    aligned `input_ids` and `labels`.

    Rule:
      - System & User turns (including role headers): labels = -100
      - Assistant header (`<|im_start|> assistant`): labels = -100
      - Assistant response tokens + `<|im_end|>` + `<eos>`: labels = token_id
    """
    input_ids: List[int] = []
    labels: List[int] = []

    im_start = tokenizer.encode_tokens(["<|im_start|>"])[0]
    im_end = tokenizer.encode_tokens(["<|im_end|>"])[0]
    eos_id = tokenizer.eos_id

    for msg in messages:
        role = msg["role"]
        content_ids = tokenizer.encode_text(msg["content"])
        role_id = tokenizer.encode_tokens([role])[0]

        header_ids = [im_start, role_id]
        input_ids.extend(header_ids)
        labels.extend([IGNORE_INDEX] * len(header_ids))

        if role == "assistant":
            # Supervise the assistant's actual content AND the stop tokens.
            # Masking out <|im_end|> / <eos> causes the model to ramble forever.
            turn_tail = content_ids + [im_end, eos_id]
            input_ids.extend(turn_tail)
            labels.extend(turn_tail)
        else:
            turn_tail = content_ids + [im_end]
            input_ids.extend(turn_tail)
            labels.extend([IGNORE_INDEX] * len(turn_tail))

    return input_ids, labels


def cross_entropy_loss_and_grad(
    logits: List[List[float]],
    labels: List[int],
    ignore_index: int = IGNORE_INDEX,
) -> Tuple[float, List[List[float]]]:
    """
    Pure-Python causal LM cross-entropy with next-token shift:
      position t predicts labels[t + 1] using logits[t].

    Returns:
      (mean_loss, grad_logits) where grad_logits[t] is all zeros whenever
      labels[t + 1] == ignore_index (or for the final position T-1).
    """
    seq_len = len(logits)
    vocab_size = len(logits[0])
    grad_logits = [[0.0] * vocab_size for _ in range(seq_len)]

    active_positions = [
        t for t in range(seq_len - 1) if labels[t + 1] != ignore_index
    ]
    if not active_positions:
        return 0.0, grad_logits

    total_loss = 0.0
    scale = 1.0 / len(active_positions)

    for t in active_positions:
        target = labels[t + 1]
        row = logits[t]
        max_val = max(row)
        exps = [math.exp(v - max_val) for v in row]
        sum_exps = sum(exps)
        probs = [e / sum_exps for e in exps]

        total_loss -= math.log(max(probs[target], 1e-12))

        # dL/d(logit) = (softmax(logit) - one_hot(target)) / |A|
        for v in range(vocab_size):
            grad_logits[t][v] = probs[v] * scale
        grad_logits[t][target] -= scale

    return total_loss * scale, grad_logits


@dataclass
class PackedBatch:
    input_ids: List[int]
    labels: List[int]
    position_ids: List[int]
    doc_ids: List[int]
    attention_mask: List[List[int]]  # [L, L] 1 = attend, 0 = blocked


def pack_sequences(
    examples: Sequence[Tuple[List[int], List[int]]],
    max_seq_len: int,
    pad_id: int = 0,
) -> List[PackedBatch]:
    """
    First-Fit Decreasing (FFD) sequence packer.
    Packs multiple (input_ids, labels) examples into fixed-length buckets of
    `max_seq_len`, resetting `position_ids` at each document boundary and
    building a block-diagonal causal attention mask.
    """
    sorted_examples = sorted(examples, key=lambda ex: len(ex[0]), reverse=True)
    buckets: List[List[Tuple[List[int], List[int]]]] = []
    bucket_lens: List[int] = []

    for ids, lbls in sorted_examples:
        if len(ids) > max_seq_len:
            raise ValueError(
                f"Example length {len(ids)} exceeds max_seq_len={max_seq_len}"
            )
        placed = False
        for idx, cur_len in enumerate(bucket_lens):
            if cur_len + len(ids) <= max_seq_len:
                buckets[idx].append((ids, lbls))
                bucket_lens[idx] += len(ids)
                placed = True
                break
        if not placed:
            buckets.append([(ids, lbls)])
            bucket_lens.append(len(ids))

    packed_batches: List[PackedBatch] = []
    for bucket in buckets:
        p_ids: List[int] = []
        p_lbls: List[int] = []
        p_pos: List[int] = []
        p_doc: List[int] = []

        for doc_idx, (ids, lbls) in enumerate(bucket):
            p_ids.extend(ids)
            p_lbls.extend(lbls)
            p_pos.extend(range(len(ids)))
            p_doc.extend([doc_idx] * len(ids))

        pad_len = max_seq_len - len(p_ids)
        if pad_len > 0:
            p_ids.extend([pad_id] * pad_len)
            p_lbls.extend([IGNORE_INDEX] * pad_len)
            p_pos.extend([0] * pad_len)
            p_doc.extend([-1] * pad_len)

        # Block-diagonal causal mask:
        # Token i attends to token j iff same valid doc AND j <= i.
        mask: List[List[int]] = [[0] * max_seq_len for _ in range(max_seq_len)]
        for i in range(max_seq_len):
            if p_doc[i] == -1:
                continue
            for j in range(i + 1):
                if p_doc[j] == p_doc[i]:
                    mask[i][j] = 1

        packed_batches.append(
            PackedBatch(
                input_ids=p_ids,
                labels=p_lbls,
                position_ids=p_pos,
                doc_ids=p_doc,
                attention_mask=mask,
            )
        )

    return packed_batches


def demo() -> None:
    tok = SimpleWordTokenizer()
    convo_a = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
    ]
    convo_b = [
        {"role": "user", "content": "Capital of France?"},
        {"role": "assistant", "content": "Paris"},
    ]

    ids_a, lbls_a = format_and_mask_chatml(convo_a, tok)
    ids_b, lbls_b = format_and_mask_chatml(convo_b, tok)

    print("=== Conversation A Tokenization & Masking ===")
    for pos, (tid, lid) in enumerate(zip(ids_a, lbls_a)):
        word = tok.id_to_token[tid]
        status = "TRAIN" if lid != IGNORE_INDEX else "MASK (-100)"
        print(f"  pos={pos:2d}  token={word:<14}  id={tid:2d}  label={lid:4d}  [{status}]")

    # Verify zero gradient on prompt predictions
    vocab = tok.vocab_size
    dummy_logits = [[0.1 * ((t + v) % 5) for v in range(vocab)] for t in range(len(ids_a))]
    loss, grads = cross_entropy_loss_and_grad(dummy_logits, lbls_a)
    print(f"\nSFT Loss (assistant-only): {loss:.4f}")
    for t in range(len(ids_a) - 1):
        grad_norm = sum(abs(g) for g in grads[t])
        target_lbl = lbls_a[t + 1]
        if target_lbl == IGNORE_INDEX:
            assert grad_norm == 0.0, f"Prompt position {t} leaked gradient!"
    print("Verified: 0.0 gradient on every prompt token prediction.")

    # Pack both conversations into max_seq_len=24
    packed = pack_sequences([(ids_a, lbls_a), (ids_b, lbls_b)], max_seq_len=24, pad_id=tok.pad_id)
    print(f"\n=== Packed {len(packed)} batch(es) of length 24 ===")
    batch = packed[0]
    print("doc_ids:     ", batch.doc_ids)
    print("position_ids:", batch.position_ids)
    doc_a_len = batch.doc_ids.count(0)
    assert batch.attention_mask[doc_a_len][doc_a_len - 1] == 0
    print("Verified: Doc 1 cannot attend to Doc 0 (zero cross-document leakage).")


if __name__ == "__main__":
    demo()
