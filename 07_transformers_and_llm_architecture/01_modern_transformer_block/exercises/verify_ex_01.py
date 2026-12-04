"""
Verification suite for Exercise 07.1.1 (ex_01_rope_and_block.py).

Run:
    python verify_ex_01.py
"""

import torch
import torch.nn.functional as F

from ex_01_rope_and_block import apply_rope, rms_norm, rotate_half, swiglu_forward


def test_rms_norm() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 7, 16) * 4.0
    w = torch.rand(16) + 0.5
    out = rms_norm(x, w, eps=1e-6)

    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype) * w
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"
    assert torch.allclose(out, ref, atol=1e-5), "RMSNorm output mismatch"
    print("[PASS] test_rms_norm")


def test_rope_relative_invariance() -> None:
    torch.manual_seed(1)
    head_dim = 16
    max_len = 32
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]

    q = torch.randn(1, 2, 1, head_dim)
    k = torch.randn(1, 2, 1, head_dim)

    # Check norm preservation
    q_rot, k_rot = apply_rope(q, k, cos[:, :, 5:6, :], sin[:, :, 5:6, :])
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5), "RoPE must preserve L2 norm"

    # Check <R_m q, R_n k> == <R_{m-n} q, k>
    m, n = 19, 7
    q_m, _ = apply_rope(q, k, cos[:, :, m : m + 1, :], sin[:, :, m : m + 1, :])
    _, k_n = apply_rope(q, k, cos[:, :, n : n + 1, :], sin[:, :, n : n + 1, :])
    dot_mn = (q_m * k_n).sum(dim=-1)

    q_diff, _ = apply_rope(q, k, cos[:, :, m - n : m - n + 1, :], sin[:, :, m - n : m - n + 1, :])
    dot_diff = (q_diff * k).sum(dim=-1)
    assert torch.allclose(dot_mn, dot_diff, atol=1e-5), "RoPE relative invariance failed"
    print("[PASS] test_rope_relative_invariance")


def test_swiglu() -> None:
    torch.manual_seed(2)
    B, T, D, H = 2, 5, 32, 96
    x = torch.randn(B, T, D)
    w1 = torch.randn(H, D) * 0.02
    w2 = torch.randn(D, H) * 0.02
    w3 = torch.randn(H, D) * 0.02

    out = swiglu_forward(x, w1, w2, w3)
    ref = F.linear(F.silu(F.linear(x, w1)) * F.linear(x, w3), w2)
    assert out.shape == (B, T, D), f"Expected {(B, T, D)}, got {out.shape}"
    assert torch.allclose(out, ref, atol=1e-5), "SwiGLU output mismatch"
    print("[PASS] test_swiglu")


if __name__ == "__main__":
    test_rms_norm()
    test_rope_relative_invariance()
    test_swiglu()
    print("All Exercise 07.1.1 tests passed!")
