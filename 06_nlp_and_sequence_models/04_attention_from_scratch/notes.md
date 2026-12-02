# 06.04 — Scaled Dot-Product Attention & Causal Masking

## First-Principles Intuition
Attention connects every token pair in O(1) path length via differentiable query-key-value lookup.

## Core Internals
- Bahdanau additive attention -> Scaled Dot-Product Attention.
- Why 1/sqrt(d_k) keeps dot-product variance at 1 so Softmax doesn't saturate.
- Causal lower-triangular -inf masking vs padding masks.

## Key Equations & Mental Checks
- `Attn(Q,K,V) = softmax((Q K^T) / sqrt(d_k) + M) V`

## Industry Context
Core kernel behind Transformers, VLMs, and Diffusion Cross-Attention.

## Common Interview Traps
- Adding -inf masks AFTER Softmax instead of BEFORE Softmax, leaking future tokens.

## Implementation Targets
- From-scratch PyTorch scaled_dot_product_attention with causal masking and gradient check.

## Exercises
- Ex 06.4.1: Prove empirically how Softmax gradients vanish at d_k=1024 without 1/sqrt(d_k) scaling.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
