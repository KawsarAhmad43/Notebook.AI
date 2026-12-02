# 10.04 — Synthetic Data Pipelines, Benchmarks & LLM-as-a-Judge

## First-Principles Intuition
Fine-tuning without rigorous deterministic and judge evals leads to silent regressions.

## Core Internals
- Rejection sampling (Best-of-N), Evol-Instruct, contamination checking.
- Deterministic evaluators (JSON schema, AST, sandboxed unit tests).
- LLM-as-a-Judge bias mitigation: position swapping, length penalty awareness, rubric anchoring.

## Key Equations & Mental Checks
- `Pairwise_WinRate = 0.5 * (Win(A,B) + (1 - Win(B,A)))`

## Industry Context
Post-training engineers spend >50% of their cycle curating evals and synthetic verification loops.

## Common Interview Traps
- Evaluating pairwise LLM judge scores in a single fixed (A,B) order where the judge favors slot A.

## Implementation Targets
- Position-swapped LLM-as-a-Judge evaluator + JSON schema automated eval runner.

## Exercises
- Ex 10.4.1: Build an automated eval harness comparing base vs fine-tuned model outputs with position-swap bias correction.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
