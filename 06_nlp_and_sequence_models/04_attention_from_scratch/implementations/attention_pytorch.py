"""Production PyTorch Scaled Dot-Product Attention & Multi-Head Attention.

Implements:
1. Batched `(B, H, T, d_k)` Scaled Dot-Product Attention with causal + padding masks.
2. Comparison against `torch.nn.functional.scaled_dot_product_attention` (FlashAttention).
3. Finite-difference gradient check (`torch.autograd.gradcheck`) in float64.

Requires PyTorch (`pip install torch`).
"""

from __future__ import annotations

import math
from typing import Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None


def manual_sdpa(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    attn_mask: Optional["torch.Tensor"] = None,
    is_causal: bool = False,
) -> "torch.Tensor":
    """Reference PyTorch SDPA for shapes (B, H, T_q, d_k) and (B, H, T_k, d_k)."""
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    if is_causal:
        t_q, t_k = q.size(-2), k.size(-2)
        causal = torch.triu(
            torch.ones(t_q, t_k, device=q.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))

    if attn_mask is not None:
        # Additive float mask (0.0 for keep, -inf for mask)
        scores = scores + attn_mask

    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, v)


if nn is not None:
    class MultiHeadAttention(nn.Module):
        def __init__(self, d_model: int, num_heads: int) -> None:
            super().__init__()
            assert d_model % num_heads == 0
            self.num_heads = num_heads
            self.d_head = d_model // num_heads
            self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)

        def forward(self, x: "torch.Tensor", is_causal: bool = True) -> "torch.Tensor":
            B, T, D = x.shape
            qkv = self.qkv_proj(x).view(B, T, 3, self.num_heads, self.d_head)
            q, k, v = qkv.unbind(dim=2)  # each (B, T, H, d_head)
            q = q.transpose(1, 2)  # (B, H, T, d_head)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
            return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D))


def verify_pytorch_attention() -> None:
    if torch is None:
        print("PyTorch not installed in this environment. Install torch to run PyTorch SDPA checks.")
        return

    torch.manual_seed(0)
    q = torch.randn(2, 4, 6, 8, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 4, 6, 8, dtype=torch.float64, requires_grad=True)
    v = torch.randn(2, 4, 6, 8, dtype=torch.float64, requires_grad=True)

    out_manual = manual_sdpa(q, k, v, is_causal=True)
    out_torch = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out_manual, out_torch, atol=1e-12)

    passed = torch.autograd.gradcheck(
        lambda qq, kk, vv: manual_sdpa(qq, kk, vv, is_causal=True),
        (q, k, v),
        eps=1e-6,
        atol=1e-5,
    )
    print(f"PyTorch SDPA parity & gradcheck passed: {passed}")


if __name__ == "__main__":
    verify_pytorch_attention()
