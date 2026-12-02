# 04.05 — FP16 vs BF16, AMP, Gradient Checkpointing & torch.compile

## First-Principles Intuition
BF16 doubles speed and halves activation VRAM without FP16 underflow headaches; activation checkpointing trades 33% compute for huge VRAM savings.

## Core Internals
- IEEE-754 FP16 (5 exp, 10 mantissa) vs BF16 (8 exp, 7 mantissa = FP32 range).
- GradScaler necessity in FP16 vs BF16 direct AMP.
- Gradient/Activation Checkpointing (recomputing forward activations during backward).
- torch.compile graph capture and operator fusion.

## Key Equations & Mental Checks
- `Checkpointing: O(L) activation VRAM -> O(sqrt(L))`

## Industry Context
Every production DL training stack relies on BF16 + Checkpointing + torch.compile.

## Common Interview Traps
- Casting Softmax/Cross-Entropy reductions directly to FP16 causing NaN underflows.

## Implementation Targets
- Modular PyTorch Trainer with BF16 AMP, gradient accumulation, checkpointing, and torch.compile.

## Exercises
- Ex 04.5.1: Benchmark FP32 vs BF16 AMP vs Activation Checkpointing on VRAM and tokens/sec.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
