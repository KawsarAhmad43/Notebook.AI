# 07.02 — KV-Cache VRAM Math, MHA/MQA/GQA/MLA & FlashAttention

## First-Principles Intuition
Autoregressive decoding is HBM memory-bandwidth bound; KV-cache dictates max batch size and context length.

## Core Internals
- KV-Cache turning O(T^2) decode compute into O(T) at the cost of VRAM.
- Exact KV-Cache memory formula.
- MHA vs MQA vs GQA vs DeepSeek MLA (low-rank compressed KV latent).
- FlashAttention tiling + online Softmax in SRAM avoiding O(T^2) HBM allocation.

## Key Equations & Mental Checks
- `KV_bytes = 2 * L * H_kv * d_h * S * B * sizeof(dtype)`

## Industry Context
Mandatory back-of-the-envelope calculation in every LLM systems interview.

## Common Interview Traps
- Confusing number of query heads H_q with KV heads H_kv in GQA KV-cache calculations.

## Implementation Targets
- KV-Cache VRAM calculator + cached vs uncached attention decode benchmark.

## Exercises
- Ex 07.2.1: Implement KV-caching in GQA attention and benchmark tok/sec speedup at sequence length 1024.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
