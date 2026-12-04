"""
Exercise 07.2.1 — Implement KV-Cache VRAM math, repeat_kv, and GQA KV-cache decoding.

Complete all TODOs, then run:
    python verify_ex_01.py
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_kv_cache_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int,
    bytes_per_elem: int = 2,
) -> int:
    """Return total KV-cache memory in bytes.

    Formula:
        2 * L * H_kv * d_h * S * B * bytes_per_elem
    """
    # TODO: Implement exact KV-cache byte formula
    raise NotImplementedError("Implement compute_kv_cache_bytes")


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads `n_rep` times along the head dimension.

    Args:
        x: (B, H_kv, T, d_h)
        n_rep: H_q // H_kv

    Returns:
        Tensor of shape (B, H_kv * n_rep, T, d_h)

    Hints:
        If n_rep == 1, return x directly.
        Otherwise unsqueeze dim=2, call .expand(B, H_kv, n_rep, T, d_h),
        and .reshape(B, H_kv * n_rep, T, d_h).
    """
    # TODO: Implement repeat_kv
    raise NotImplementedError("Implement repeat_kv")


class GQAAttentionExercise(nn.Module):
    """Grouped-Query Attention with incremental KV-caching."""

    def __init__(self, d_model: int, n_q_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_q_heads // n_kv_heads
        self.head_dim = d_model // n_q_heads

        self.wq = nn.Linear(d_model, n_q_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_q_heads * self.head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass with optional KV-cache.

        Hints:
            1. Project x -> q (B, H_q, T_new, d_h), k (B, H_kv, T_new, d_h), v (B, H_kv, T_new, d_h).
            2. If past_kv is not None, concatenate past_k and k along dim=2 (same for v).
            3. Save new_cache = (k, v) if use_cache else None (BEFORE repeat_kv!).
            4. Expand k and v using repeat_kv(..., self.n_rep).
            5. Compute causal scaled dot-product attention when T_new > 1, then project with self.wo.
        """
        # TODO: Implement GQA forward with KV-cache
        raise NotImplementedError("Implement GQAAttentionExercise.forward")
