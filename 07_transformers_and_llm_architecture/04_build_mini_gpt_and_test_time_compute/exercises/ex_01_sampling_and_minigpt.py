"""
Exercise 07.4.1 — Implement Top-K, Top-P (Nucleus), and KV-Cached Sampling.

Complete all TODOs below, then run:
    python verify_ex_01.py
"""

import torch
import torch.nn.functional as F


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Mask all logits outside the Top-K highest values to -inf.

    Args:
        logits: (B, V)
        top_k: Number of top tokens to keep (if <= 0, return logits unchanged).
    """
    # TODO: Implement Top-K masking
    raise NotImplementedError("Implement apply_top_k")


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filtering: keep smallest set of top tokens whose cumulative prob >= top_p.

    Args:
        logits: (B, V)
        top_p: Cumulative probability threshold in (0, 1].

    Hints:
        1. If top_p >= 1.0, return logits unchanged.
        2. Sort logits descending: sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1).
        3. Compute sorted_probs = F.softmax(sorted_logits, dim=-1) and cum_probs = torch.cumsum(sorted_probs, dim=-1).
        4. Mask where (cum_probs - sorted_probs) > top_p (this ALWAYS keeps the top-1 token!).
        5. Scatter sorted_logits back to original indices using torch.zeros_like(logits).scatter(-1, sorted_idx, sorted_logits).
    """
    # TODO: Implement Top-P (Nucleus) masking
    raise NotImplementedError("Implement apply_top_p")


@torch.no_grad()
def generate_kv_cached(
    model,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Generate `max_new_tokens` using prefill + incremental KV-cache decoding.

    Hints:
        1. Prefill: logits, kvs = model(prompt_ids, use_cache=True)
        2. Loop `max_new_tokens` times:
           - Extract next_logits = logits[:, -1, :]
           - If temperature <= 0: next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
           - Else: divide by temperature, apply apply_top_k and apply_top_p, softmax -> torch.multinomial(..., 1)
           - Append next_tok to generated
           - Run incremental step: logits, kvs = model(next_tok, past_kvs=kvs, use_cache=True)
    """
    # TODO: Implement KV-cached generation loop
    raise NotImplementedError("Implement generate_kv_cached")
