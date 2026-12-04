"""
07.04 — Standalone Modern Mini-GPT (RMSNorm, RoPE, GQA, SwiGLU, Tied Head, KV-Cache).

Run directly to train briefly on a built-in text snippet and sample with KV-cache:
    python mini_gpt.py
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MiniGPTConfig:
    vocab_size: int = 128
    d_model: int = 128
    n_layers: int = 4
    n_q_heads: int = 4
    n_kv_heads: int = 2
    max_seq_len: int = 256
    rope_base: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        out = (x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)
        return out * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 256, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        emb = torch.cat((torch.outer(t, inv_freq), torch.outer(t, inv_freq)), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int, offset: int, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.cos_cached[:, :, offset : offset + seq_len, :].to(dtype),
            self.sin_cached[:, :, offset : offset + seq_len, :].to(dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    B, H_kv, T, D = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, T, D).reshape(B, H_kv * n_rep, T, D)


class GQAAttention(nn.Module):
    def __init__(self, cfg: MiniGPTConfig, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.n_q_heads = cfg.n_q_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_q_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_q_heads
        self.rope = rope

        self.wq = nn.Linear(cfg.d_model, self.n_q_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T_new, _ = x.shape
        offset = 0 if past_kv is None else past_kv[0].shape[2]

        q = self.wq(x).view(B, T_new, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T_new, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T_new, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(T_new, offset=offset, dtype=q.dtype)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_cache = (k, v) if use_cache else None

        k_rep = _repeat_kv(k, self.n_rep)
        v_rep = _repeat_kv(v, self.n_rep)
        T_total = k_rep.shape[2]

        scores = (q @ k_rep.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if T_new > 1:
            q_pos = torch.arange(offset, T_total, device=x.device)[:, None]
            k_pos = torch.arange(T_total, device=x.device)[None, :]
            mask = torch.where(k_pos <= q_pos, 0.0, float("-inf")).to(scores.dtype)
            scores = scores + mask[None, None, :, :]

        out = (F.softmax(scores, dim=-1) @ v_rep).transpose(1, 2).contiguous().view(B, T_new, -1)
        return self.wo(out), new_cache


class SwiGLU(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        hidden = int(2 * (4 * d_model) / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: MiniGPTConfig, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = GQAAttention(cfg, rope)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        h, cache = self.attn(self.attn_norm(x), past_kv=past_kv, use_cache=use_cache)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, cache


class MiniGPT(nn.Module):
    """Full Modern Decoder LLM with tied embeddings & KV-cache support."""

    def __init__(self, cfg: MiniGPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        head_dim = cfg.d_model // cfg.n_q_heads
        self.rope = RotaryEmbedding(head_dim, cfg.max_seq_len, cfg.rope_base)
        self.layers = nn.ModuleList([DecoderBlock(cfg, self.rope) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        x = self.tok_emb(input_ids)
        new_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.layers):
            layer_past = None if past_kvs is None else past_kvs[i]
            x, cache = layer(x, past_kv=layer_past, use_cache=use_cache)
            if use_cache and cache is not None:
                new_kvs.append(cache)
        x = self.norm(x)
        # Tied LM head: reuse tok_emb.weight
        logits = F.linear(x, self.tok_emb.weight)
        return logits, (new_kvs if use_cache else None)


def sample_next_token(
    logits: torch.Tensor,
    generated_ids: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    """Sample next token from logits (B, V) with penalty, temperature, Top-K, Top-P."""
    logits = logits.clone()

    if repetition_penalty != 1.0 and generated_ids is not None:
        for b in range(logits.shape[0]):
            seen = torch.unique(generated_ids[b])
            scores = logits[b, seen]
            logits[b, seen] = torch.where(scores > 0, scores / repetition_penalty, scores * repetition_penalty)

    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.shape[-1])
        kth_vals = torch.topk(logits, k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth_vals, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Remove tokens with cumulative prob above top_p, but always keep top-1
        remove_mask = (cum_probs - sorted_probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        logits = torch.zeros_like(logits).scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(
    model: MiniGPT,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_k: int = 20,
    top_p: float = 0.9,
) -> torch.Tensor:
    model.eval()
    # Prefill
    logits, kvs = model(prompt_ids, use_cache=True)
    generated = prompt_ids
    next_tok = sample_next_token(logits[:, -1, :], generated, temperature, top_k, top_p)
    generated = torch.cat([generated, next_tok], dim=1)

    # Incremental KV-cached decode
    for _ in range(max_new_tokens - 1):
        logits, kvs = model(next_tok, past_kvs=kvs, use_cache=True)
        next_tok = sample_next_token(logits[:, -1, :], generated, temperature, top_k, top_p)
        generated = torch.cat([generated, next_tok], dim=1)
    return generated


def _demo_train_and_sample() -> None:
    torch.manual_seed(42)
    text = (
        "Pre-RMSNorm keeps gradients stable. SwiGLU gates information. "
        "RoPE rotates queries and keys. KV-cache accelerates decoding. "
    ) * 12
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    cfg = MiniGPTConfig(vocab_size=len(chars), d_model=64, n_layers=2, n_q_heads=4, n_kv_heads=2)
    model = MiniGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

    seq_len = 48
    for step in range(80):
        idx = torch.randint(0, len(data) - seq_len - 1, (16,))
        x = torch.stack([data[i : i + seq_len] for i in idx])
        y = torch.stack([data[i + 1 : i + seq_len + 1] for i in idx])
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    prompt = torch.tensor([[stoi[c] for c in "RoPE "]], dtype=torch.long)
    out_ids = generate(model, prompt, max_new_tokens=40, temperature=0.7, top_k=10, top_p=0.9)
    print("Final train loss:", round(float(loss), 3))
    print("Generated:", "".join(itos[int(i)] for i in out_ids[0]))


if __name__ == "__main__":
    _demo_train_and_sample()
