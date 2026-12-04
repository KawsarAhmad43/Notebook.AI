"""
07.02 — Grouped-Query Attention (GQA) with KV-Cache + Tiled Online Softmax Demo.

Run directly to verify correctness and benchmark cached vs uncached decode:
    python kv_cache_gqa.py
"""

import math
import time
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand (B, H_kv, T, d_h) -> (B, H_kv * n_rep, T, d_h) for GQA."""
    if n_rep == 1:
        return x
    B, H_kv, T, d_h = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, T, d_h).reshape(B, H_kv * n_rep, T, d_h)


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention supporting both prefill and incremental KV-cache decode."""

    def __init__(self, d_model: int, n_q_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        if n_q_heads % n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if d_model % n_q_heads != 0:
            raise ValueError("d_model must be divisible by n_q_heads")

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
        B, T_new, _ = x.shape

        q = self.wq(x).view(B, T_new, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T_new, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T_new, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_cache = (k, v) if use_cache else None

        # Expand KV heads to match Q heads
        k_rep = repeat_kv(k, self.n_rep)
        v_rep = repeat_kv(v, self.n_rep)

        T_total = k_rep.shape[2]
        scores = (q @ k_rep.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal mask only needed when T_new > 1 (prefill / full-sequence pass)
        if T_new > 1:
            past_len = T_total - T_new
            # Query row i (at global pos past_len + i) can attend up to col past_len + i
            q_pos = torch.arange(past_len, T_total, device=x.device)[:, None]
            k_pos = torch.arange(T_total, device=x.device)[None, :]
            mask = torch.where(k_pos <= q_pos, 0.0, float("-inf")).to(scores.dtype)
            scores = scores + mask[None, None, :, :]

        attn = F.softmax(scores, dim=-1)
        out = (attn @ v_rep).transpose(1, 2).contiguous().view(B, T_new, -1)
        return self.wo(out), new_cache


def tiled_online_softmax_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 32,
) -> torch.Tensor:
    """Educational FlashAttention-style tiled online softmax (no O(T^2) matrix).

    Args:
        q, k, v: (B, H, T, d_h)
    """
    B, H, T, d_h = q.shape
    scale = 1.0 / math.sqrt(d_h)
    out = torch.zeros_like(q)

    for q_start in range(0, T, block_size):
        q_end = min(q_start + block_size, T)
        q_blk = q[:, :, q_start:q_end, :]  # (B, H, Bq, d_h)
        bq = q_end - q_start

        m_i = torch.full((B, H, bq, 1), float("-inf"), device=q.device, dtype=q.dtype)
        l_i = torch.zeros((B, H, bq, 1), device=q.device, dtype=q.dtype)
        o_i = torch.zeros((B, H, bq, d_h), device=q.device, dtype=q.dtype)

        for kv_start in range(0, T, block_size):
            kv_end = min(kv_start + block_size, T)
            k_blk = k[:, :, kv_start:kv_end, :]
            v_blk = v[:, :, kv_start:kv_end, :]

            scores = (q_blk @ k_blk.transpose(-2, -1)) * scale
            m_blk = scores.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_blk)

            alpha = torch.exp(m_i - m_new)
            p_blk = torch.exp(scores - m_new)

            l_i = l_i * alpha + p_blk.sum(dim=-1, keepdim=True)
            o_i = o_i * alpha + (p_blk @ v_blk)
            m_i = m_new

        out[:, :, q_start:q_end, :] = o_i / l_i

    return out


@torch.no_grad()
def benchmark_decode(seq_len: int = 512, d_model: int = 256) -> None:
    torch.manual_seed(0)
    attn = GroupedQueryAttention(d_model=d_model, n_q_heads=8, n_kv_heads=2).eval()
    tokens = torch.randn(1, seq_len, d_model)

    # Verify equivalence between full forward and cached step-by-step forward
    full_out, _ = attn(tokens, use_cache=False)

    cache = None
    cached_outs = []
    for t in range(seq_len):
        step_out, cache = attn(tokens[:, t : t + 1, :], past_kv=cache, use_cache=True)
        cached_outs.append(step_out)
    cached_cat = torch.cat(cached_outs, dim=1)
    assert torch.allclose(full_out, cached_cat, atol=1e-5), "Cached decode mismatch!"

    # Verify tiled online softmax matches standard attention
    q = torch.randn(2, 4, 70, 32)
    k = torch.randn(2, 4, 70, 32)
    v = torch.randn(2, 4, 70, 32)
    ref_attn = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(32), dim=-1) @ v
    tiled_attn = tiled_online_softmax_attention(q, k, v, block_size=16)
    assert torch.allclose(ref_attn, tiled_attn, atol=1e-5), "Tiled online softmax mismatch!"

    # Timing comparison: uncached vs cached autoregressive loop
    t0 = time.perf_counter()
    for t in range(1, seq_len + 1):
        _ = attn(tokens[:, :t, :], use_cache=False)
    uncached_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    cache = None
    for t in range(seq_len):
        _, cache = attn(tokens[:, t : t + 1, :], past_kv=cache, use_cache=True)
    cached_s = time.perf_counter() - t0

    print(
        f"Seq={seq_len} | Uncached: {uncached_s:.3f}s ({seq_len / uncached_s:.1f} tok/s) | "
        f"Cached: {cached_s:.3f}s ({seq_len / cached_s:.1f} tok/s) | "
        f"Speedup: {uncached_s / cached_s:.2f}x"
    )


if __name__ == "__main__":
    benchmark_decode(seq_len=512)
