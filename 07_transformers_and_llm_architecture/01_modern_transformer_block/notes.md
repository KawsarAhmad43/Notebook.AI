# 07.01 — Modern Decoder Block: Pre-Norm, SwiGLU & RoPE

## First-Principles Intuition
Modern LLMs use Pre-RMSNorm, SwiGLU gated MLPs, and Rotary Position Embeddings for stability and relative distance awareness.

## Core Internals
- Pre-Norm residual stream vs Post-Norm.
- SwiGLU: (xW_1 * SiLU(xW_3))W_2 with 8/3*d hidden size.
- RoPE 2D rotation making <R_m q, R_n k> depend solely on (m-n); NTK/YaRN context extension.

## Key Equations & Mental Checks
- `<R_m q, R_n k> = Re(sum q_j k_j^* e^{i (m-n) theta_j})`

## Industry Context
Tested relentlessly in LLM research and architecture interviews.

## Common Interview Traps
- Applying RoPE to Values (V) instead of only Queries (Q) and Keys (K).

## Implementation Targets
- From-scratch RMSNorm, SwiGLU, and RoPE modules with unit tests.

## Exercises
- Ex 07.1.1: Implement RoPE from scratch and assert <R_m q, R_n k> == <R_{m-n} q, k>.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
