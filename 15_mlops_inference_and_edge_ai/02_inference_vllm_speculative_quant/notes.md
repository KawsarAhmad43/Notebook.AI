# 15.02 — LLM Inference: PagedAttention, Speculative Decoding & Quantization

## First-Principles Intuition
Naive serving wastes 70% KV-cache VRAM on fragmentation and runs at <5% GPU compute utilization during decode.

## Core Internals
- Roofline: Compute-bound Prefill (TTFT) vs Bandwidth-bound Decode (TPOT).
- Continuous Batching + PagedAttention (vLLM virtual memory KV blocks + prefix sharing).
- Speculative Decoding: small draft model + single-pass parallel target verification (lossless 2x-3x).
- PTQ Quantization: INT8/FP8, AWQ, GPTQ, GGUF.

## Key Equations & Mental Checks
- `Speedup_spec ~ (1 + E[accepted]) / (1 + c * gamma)`

## Industry Context
Directly determines serving GPU bill and P99 latency in production AI products.

## Common Interview Traps
- Evaluating LLM serving purely on batch=1 latency while ignoring throughput/dollar at batch=64.

## Implementation Targets
- Quantization benchmark (FP16 vs INT8 vs 4-bit) + Speculative Decoding simulator.

## Exercises
- Ex 15.2.1: Benchmark FP16 vs INT8 vs 4-bit model inference on VRAM, TTFT, tok/sec, and perplexity.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
