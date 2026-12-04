"""
Verification suite for Exercise 07.4.1 (ex_01_sampling_and_minigpt.py).

Run:
    python verify_ex_01.py
"""

import os
import sys

import torch
import torch.nn.functional as F

# Allow importing MiniGPT from ../implementations/mini_gpt.py
sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "implementations")),
)
from mini_gpt import MiniGPT, MiniGPTConfig  # noqa: E402
from ex_01_sampling_and_minigpt import apply_top_k, apply_top_p, generate_kv_cached  # noqa: E402


def test_top_k() -> None:
    logits = torch.tensor([[1.0, 5.0, 3.0, 2.0]])
    filtered = apply_top_k(logits, top_k=2)
    assert torch.isfinite(filtered[0, 1]) and torch.isfinite(filtered[0, 2])
    assert torch.isneginf(filtered[0, 0]) and torch.isneginf(filtered[0, 3])
    print("[PASS] test_top_k")


def test_top_p_including_edge_case() -> None:
    # Edge case: top-1 token already has prob > 0.9; must NOT mask out everything!
    logits = torch.tensor([[10.0, 1.0, 0.0, -5.0]])
    filtered = apply_top_p(logits, top_p=0.5)
    probs = F.softmax(filtered, dim=-1)
    assert not torch.isnan(probs).any(), "Top-P masked out all tokens!"
    assert torch.isclose(probs[0, 0], torch.tensor(1.0)), f"Expected top-1 prob 1.0, got {probs}"
    print("[PASS] test_top_p_including_edge_case")


def test_kv_cached_generation() -> None:
    torch.manual_seed(0)
    cfg = MiniGPTConfig(vocab_size=32, d_model=64, n_layers=2, n_q_heads=4, n_kv_heads=2)
    model = MiniGPT(cfg).eval()
    prompt = torch.tensor([[1, 5, 9, 3]])

    # Greedy KV-cached generation must match uncached full-forward greedy generation
    cached_out = generate_kv_cached(model, prompt, max_new_tokens=10, temperature=0.0)
    assert cached_out.shape == (1, 14)

    uncached = prompt.clone()
    with torch.no_grad():
        for _ in range(10):
            logits, _ = model(uncached, use_cache=False)
            next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            uncached = torch.cat([uncached, next_tok], dim=1)

    assert torch.equal(cached_out, uncached), "KV-cached greedy output differs from uncached!"

    # Diverse sampling check with T > 0
    s1 = generate_kv_cached(model, prompt, max_new_tokens=12, temperature=1.0, top_k=10, top_p=0.9)
    s2 = generate_kv_cached(model, prompt, max_new_tokens=12, temperature=1.0, top_k=10, top_p=0.9)
    assert s1.shape == (1, 16) and s2.shape == (1, 16)
    print("[PASS] test_kv_cached_generation")


if __name__ == "__main__":
    test_top_k()
    test_top_p_including_edge_case()
    test_kv_cached_generation()
    print("All Exercise 07.4.1 tests passed!")
