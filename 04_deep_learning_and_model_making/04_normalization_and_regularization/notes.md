# 04.04 — BatchNorm vs LayerNorm vs RMSNorm, Dropout & Clipping

## First-Principles Intuition
Normalization choice dictates batch independence, sequence compatibility, and fused kernel speed.

## Core Internals
- BatchNorm (batch-axis stats + train/eval trap).
- LayerNorm (per-token feature axis) vs RMSNorm (no mean subtraction, 15% faster).
- Inverted Dropout and Label Smoothing.

## Key Equations & Mental Checks
- `RMSNorm(x) = x / sqrt(mean(x^2) + eps) * gamma`

## Industry Context
LLM architectures standardized on Pre-RMSNorm; knowing exact normalized tensor axes is an interview staple.

## Common Interview Traps
- Using BatchNorm on variable-length sequences or batch size 1 without noticing train/eval drift.

## Implementation Targets
- From-scratch BatchNorm1d, LayerNorm, and RMSNorm + 'Broken Network Clinic' debugger.

## Exercises
- Ex 04.4.1: Diagnose and fix 5 deliberately broken PyTorch scripts (logits/loss, zero_grad, BN eval, exploding grads, bad init).

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
