"""
07.02 — KV-Cache VRAM Calculator for MHA, GQA, MQA, and DeepSeek MLA.

Run directly:
    python vram_calculator.py
"""

from dataclasses import dataclass


DTYPE_BYTES = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "fp8": 1,
    "int8": 1,
}


@dataclass(frozen=True)
class ModelAttentionSpec:
    name: str
    n_layers: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    mla_latent_dim: int = 0
    mla_rope_dim: int = 0


def kv_cache_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    dtype: str = "bf16",
) -> int:
    """Exact KV-cache memory in bytes: 2 * L * H_kv * d_h * S * B * sizeof(dtype)."""
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {list(DTYPE_BYTES)}")
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size * DTYPE_BYTES[dtype]


def mla_cache_bytes(
    n_layers: int,
    latent_dim: int,
    rope_dim: int,
    seq_len: int,
    batch_size: int = 1,
    dtype: str = "bf16",
) -> int:
    """DeepSeek MLA caches only compressed KV latent (d_c) + decoupled RoPE key (d_r)."""
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    return n_layers * (latent_dim + rope_dim) * seq_len * batch_size * DTYPE_BYTES[dtype]


def bytes_to_gib(num_bytes: int) -> float:
    return num_bytes / (1024 ** 3)


def max_batch_size(
    free_vram_gib: float,
    spec: ModelAttentionSpec,
    seq_len: int,
    dtype: str = "bf16",
) -> int:
    """Compute max concurrent sequences fitting inside `free_vram_gib`."""
    per_seq_bytes = kv_cache_bytes(
        spec.n_layers, spec.n_kv_heads, spec.head_dim, seq_len, batch_size=1, dtype=dtype
    )
    return int((free_vram_gib * (1024 ** 3)) // per_seq_bytes)


def main() -> None:
    specs = [
        ModelAttentionSpec("Llama-3-8B (GQA-8)", n_layers=32, n_q_heads=32, n_kv_heads=8, head_dim=128),
        ModelAttentionSpec("Llama-3-8B (if MHA-32)", n_layers=32, n_q_heads=32, n_kv_heads=32, head_dim=128),
        ModelAttentionSpec("Llama-3-70B (GQA-8)", n_layers=80, n_q_heads=64, n_kv_heads=8, head_dim=128),
        ModelAttentionSpec("Llama-3-70B (if MQA-1)", n_layers=80, n_q_heads=64, n_kv_heads=1, head_dim=128),
    ]

    seq_len = 8192
    batch_size = 8
    dtype = "bf16"

    print(f"KV-Cache VRAM Comparison (S={seq_len}, B={batch_size}, dtype={dtype})")
    print("-" * 72)
    for s in specs:
        total_bytes = kv_cache_bytes(s.n_layers, s.n_kv_heads, s.head_dim, seq_len, batch_size, dtype)
        per_tok_kib = kv_cache_bytes(s.n_layers, s.n_kv_heads, s.head_dim, 1, 1, dtype) / 1024
        print(
            f"{s.name:<26} | {per_tok_kib:6.1f} KiB/tok | "
            f"Total: {bytes_to_gib(total_bytes):6.2f} GiB"
        )

    # Compare MLA vs MHA for a 60-layer model
    mla_bytes = mla_cache_bytes(
        n_layers=60, latent_dim=512, rope_dim=64, seq_len=seq_len, batch_size=batch_size, dtype=dtype
    )
    mha_equiv = kv_cache_bytes(
        n_layers=60, n_kv_heads=128, head_dim=128, seq_len=seq_len, batch_size=batch_size, dtype=dtype
    )
    print("-" * 72)
    print(
        f"60-layer MLA (d_c=512, d_r=64): {bytes_to_gib(mla_bytes):.2f} GiB "
        f"vs MHA (128 heads): {bytes_to_gib(mha_equiv):.2f} GiB "
        f"({mha_equiv / mla_bytes:.1f}x reduction)"
    )


if __name__ == "__main__":
    main()
