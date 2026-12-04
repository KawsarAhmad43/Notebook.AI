"""
Exercise 07.1.1 — Implement RMSNorm, RoPE, and SwiGLU from scratch.

Complete all TODOs below, then run:
    python verify_ex_01.py
"""

from typing import Tuple

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply RMSNorm to the last dimension of x.

    Args:
        x: Input tensor of shape (..., D).
        weight: Learnable scale parameter of shape (D,).
        eps: Small constant for numerical stability.

    Hints:
        1. Cast x to torch.float32 before squaring.
        2. Compute mean of squares along dim=-1 with keepdim=True.
        3. Multiply by torch.rsqrt(mean_sq + eps), cast back to x.dtype, then scale by weight.
    """
    # TODO: Implement RMSNorm
    raise NotImplementedError("Implement rms_norm")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split the last dimension in half [x1, x2] and return [-x2, x1]."""
    # TODO: Implement rotate_half
    raise NotImplementedError("Implement rotate_half")


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries and keys using precomputed cos and sin tables.

    Args:
        q: (B, H, T, head_dim)
        k: (B, H, T, head_dim)
        cos: (1, 1, T, head_dim)
        sin: (1, 1, T, head_dim)

    Hints:
        q_rot = q * cos + rotate_half(q) * sin
        (Do the same for k; NEVER apply RoPE to V.)
    """
    # TODO: Implement apply_rope
    raise NotImplementedError("Implement apply_rope")


def swiglu_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
) -> torch.Tensor:
    """Compute SwiGLU(x) = (SiLU(x @ w1.T) * (x @ w3.T)) @ w2.T.

    Args:
        x: (B, T, D)
        w1: Gate projection weight (hidden_dim, D)
        w2: Down projection weight (D, hidden_dim)
        w3: Up projection weight (hidden_dim, D)

    Hints:
        Use F.linear(x, w) and F.silu(...).
    """
    # TODO: Implement swiglu_forward
    raise NotImplementedError("Implement swiglu_forward")
