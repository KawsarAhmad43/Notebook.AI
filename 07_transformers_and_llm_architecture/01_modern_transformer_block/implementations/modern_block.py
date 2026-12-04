"""
07.01 — Modern Decoder Block: Pre-RMSNorm, SwiGLU, and RoPE (From Scratch in PyTorch).

Run directly to execute built-in unit tests:
    python modern_block.py
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Upcasts to float32 for variance calculation to prevent bf16/fp16 underflow/overflow.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * rms).to(x.dtype)
        return out * self.weight


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network: (SiLU(x W1) * (x W3)) W2.

    Default hidden_dim uses (8/3) * d_model rounded to `multiple_of` so total
    parameters (3 * d * hidden_dim) match a standard 2-layer 4d FFN (8 * d^2).
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: Optional[int] = None,
        multiple_of: int = 128,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(2 * (4 * d_model) / 3)
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(d_model, hidden_dim, bias=bias)  # gate branch
        self.w3 = nn.Linear(d_model, hidden_dim, bias=bias)  # up branch
        self.w2 = nn.Linear(hidden_dim, d_model, bias=bias)  # down projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split last dim into two halves [x1, x2] and return [-x2, x1]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embeddings to Queries and Keys (NEVER Values).

    Args:
        q: (B, H, T, head_dim)
        k: (B, H_kv, T, head_dim)
        cos: (1, 1, T, head_dim)
        sin: (1, 1, T, head_dim)
    """
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


class RotaryEmbedding(nn.Module):
    """Precomputes RoPE cos/sin tables in float32 for a given max sequence length."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 4096,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # (T, head_dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (T, head_dim)
        # Shape (1, 1, T, head_dim) for broadcasting over (B, H, T, head_dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(
        self, seq_len: int, offset: int = 0, dtype: torch.dtype = torch.float32
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        if needed > self.cos_cached.shape[2]:
            self._build_cache(needed)
        cos = self.cos_cached[:, :, offset : offset + seq_len, :].to(dtype)
        sin = self.sin_cached[:, :, offset : offset + seq_len, :].to(dtype)
        return cos, sin


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE on Q and K only."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int = 4096,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(T, dtype=q.dtype)
        q, k = apply_rope(q, k, cos, sin)

        # Scaled dot-product attention with causal mask
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.full((T, T), float("-inf"), device=x.device, dtype=scores.dtype),
            diagonal=1,
        )
        attn = F.softmax(scores + causal_mask, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(out)


class ModernTransformerBlock(nn.Module):
    """Pre-RMSNorm Decoder Block: Attention + SwiGLU FFN with clean residual highway."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden_dim: Optional[int] = None,
        max_seq_len: int = 4096,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model, n_heads, max_seq_len=max_seq_len, rope_base=rope_base
        )
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim=ffn_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


def _run_self_tests() -> None:
    torch.manual_seed(42)

    # 1. RMSNorm check
    norm = RMSNorm(8)
    x = torch.randn(2, 5, 8) * 3.0
    y = norm(x)
    rms_after = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms_after, torch.ones_like(rms_after), atol=1e-5)

    # 2. RoPE relative-position invariance: <R_m q, R_n k> == <R_{m-n} q, k>
    rope = RotaryEmbedding(head_dim=16, max_seq_len=64)
    q = torch.randn(1, 1, 1, 16)
    k = torch.randn(1, 1, 1, 16)
    m, n = 17, 5
    cos_all, sin_all = rope(32)

    q_m = (q * cos_all[:, :, m : m + 1]) + (rotate_half(q) * sin_all[:, :, m : m + 1])
    k_n = (k * cos_all[:, :, n : n + 1]) + (rotate_half(k) * sin_all[:, :, n : n + 1])
    dot_mn = (q_m * k_n).sum()

    q_diff = (q * cos_all[:, :, m - n : m - n + 1]) + (
        rotate_half(q) * sin_all[:, :, m - n : m - n + 1]
    )
    dot_diff = (q_diff * k).sum()
    assert torch.allclose(dot_mn, dot_diff, atol=1e-5), f"{dot_mn} vs {dot_diff}"

    # 3. Full block forward pass
    block = ModernTransformerBlock(d_model=128, n_heads=4)
    h = torch.randn(2, 16, 128)
    out = block(h)
    assert out.shape == h.shape
    print("All 07.01 ModernTransformerBlock self-tests passed!")


if __name__ == "__main__":
    _run_self_tests()
