# 07.03 — Mixture-of-Experts (MoE), Mamba SSMs & Scaling Laws

## First-Principles Intuition
MoE decouples total parameter knowledge from active per-token FLOPs; Chinchilla laws govern optimal compute allocation.

## Core Internals
- Sparse Top-K router gating, load-balancing auxiliary loss (or bias-based auxiliary-free balancing), shared experts.
- Selective State-Space Models (Mamba) for O(T) inference + Hybrid Attention-SSM blocks.
- Chinchilla Scaling Laws (D ~ 20N) vs inference-optimal over-training (Llama-3 style).

## Key Equations & Mental Checks
- `FLOPs_train ~ 6 * N_active * D_tokens`

## Industry Context
Powers DeepSeek-V3, Mixtral, Gemini variants, and hybrid edge architectures.

## Common Interview Traps
- Omitting load balancing in MoE, causing router collapse onto 1 expert.

## Implementation Targets
- Sparse Top-2 MoE FFN layer in PyTorch with load-balancing loss.

## Exercises
- Ex 07.3.1: Train a toy Top-2 MoE layer and verify balanced expert utilization.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
