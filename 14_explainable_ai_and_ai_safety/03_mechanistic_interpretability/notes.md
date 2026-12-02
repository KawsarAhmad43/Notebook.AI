# 14.03 — Mechanistic Interpretability (Superposition, SAEs & Logit Lens)

## First-Principles Intuition
Instead of treating LLMs as black boxes, mechanistic interpretability reverse-engineers human-readable features and causal circuits inside weights.

## Core Internals
- Linear Representation Hypothesis & Superposition (N >> d_model features).
- Polysemantic neurons -> Sparse Autoencoders (SAEs) extracting monosemantic directions.
- Logit Lens (intermediate residual -> unembedding) and Activation Patching / Causal Tracing.

## Key Equations & Mental Checks
- `L_SAE = ||x - x_hat||_2^2 + lambda ||f||_1`

## Industry Context
Core frontier safety research track at Google DeepMind and Anthropic.

## Common Interview Traps
- Assuming individual MLP neurons map 1-to-1 to single concepts.

## Implementation Targets
- Logit Lens on Phase 07 Mini-GPT + toy Sparse Autoencoder on MLP activations.

## Exercises
- Ex 14.3.1: Attach a Logit Lens to Mini-GPT and train a sparse autoencoder on intermediate residual states.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
