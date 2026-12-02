# 07.04 — Capstone: Mini-GPT from Scratch & Test-Time Compute (PRM/MCTS)

## First-Principles Intuition
Assembling a full modern Transformer from scratch and scaling inference-time search unlocks reasoning beyond single-pass decoding.

## Core Internals
- Full Decoder wiring: Embeddings, Tied Head, RoPE, GQA, SwiGLU, RMSNorm, KV-Cache.
- Decoding: Greedy, Temperature, Top-K, Top-P (Nucleus), Repetition Penalty.
- Test-Time Compute Scaling: Best-of-N sampling, Majority Voting (Self-Consistency), Process Reward Models (PRMs) & MCTS step search.

## Key Equations & Mental Checks
- `P_success(N) = 1 - (1 - p_pass1)^N`

## Industry Context
Spending test-time compute (search + verification) rivals scaling model size 10x on math/code.

## Common Interview Traps
- Sampling with temperature=0 while expecting diverse Best-of-N candidates.

## Implementation Targets
- Standalone mini_gpt.py trained on text + Best-of-N/self-consistency verifier demo.

## Exercises
- Ex 07.4.1: Train Mini-GPT from scratch and implement Top-K + Top-P + KV-cached sampling.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
