"""
Verification suite for Exercise 07.2.1 (ex_01_gqa_kv_cache.py).

Run:
    python verify_ex_01.py
"""

import time
import torch

from ex_01_gqa_kv_cache import GQAAttentionExercise, compute_kv_cache_bytes, repeat_kv


def test_kv_cache_bytes() -> None:
    # Llama-3-8B: L=32, H_kv=8, d_h=128, S=8192, B=1, bf16 (2 bytes) -> 1.0 GiB
    b = compute_kv_cache_bytes(
        n_layers=32, n_kv_heads=8, head_dim=128, seq_len=8192, batch_size=1, bytes_per_elem=2
    )
    assert b == 1024 ** 3, f"Expected 1 GiB ({1024**3}), got {b}"
    print("[PASS] test_kv_cache_bytes")


def test_repeat_kv() -> None:
    x = torch.arange(2 * 2 * 3 * 4, dtype=torch.float32).reshape(2, 2, 3, 4)
    y = repeat_kv(x, n_rep=3)
    assert y.shape == (2, 6, 3, 4), f"Unexpected shape {y.shape}"
    assert torch.equal(y[:, 0], x[:, 0]) and torch.equal(y[:, 2], x[:, 0])
    assert torch.equal(y[:, 3], x[:, 1]) and torch.equal(y[:, 5], x[:, 1])
    print("[PASS] test_repeat_kv")


@torch.no_grad()
def test_gqa_cached_vs_uncached_and_benchmark() -> None:
    torch.manual_seed(42)
    seq_len = 1024
    d_model = 256
    attn = GQAAttentionExercise(d_model=d_model, n_q_heads=8, n_kv_heads=2).eval()
    tokens = torch.randn(1, seq_len, d_model)

    # Full-sequence reference (first 128 tokens for fast exact check)
    full_out, _ = attn(tokens[:, :128, :], use_cache=False)
    cache = None
    step_outs = []
    for t in range(128):
        out_t, cache = attn(tokens[:, t : t + 1, :], past_kv=cache, use_cache=True)
        step_outs.append(out_t)
    cached_out = torch.cat(step_outs, dim=1)
    assert torch.allclose(full_out, cached_out, atol=1e-5), "Cached GQA output mismatch!"
    assert cache[0].shape == (1, 2, 128, 32), "Cache must store H_kv heads, not H_q!"

    # Benchmark at seq_len=1024
    t0 = time.perf_counter()
    cache = None
    for t in range(seq_len):
        _, cache = attn(tokens[:, t : t + 1, :], past_kv=cache, use_cache=True)
    cached_s = time.perf_counter() - t0

    print(f"[PASS] test_gqa_cached_vs_uncached (1024-token cached decode: {seq_len / cached_s:.1f} tok/s)")


if __name__ == "__main__":
    test_kv_cache_bytes()
    test_repeat_kv()
    test_gqa_cached_vs_uncached_and_benchmark()
    print("All Exercise 07.2.1 tests passed!")
