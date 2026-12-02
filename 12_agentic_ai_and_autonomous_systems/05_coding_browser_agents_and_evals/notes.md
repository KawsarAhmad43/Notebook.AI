# 12.05 — Coding Agents, Browser/GUI Agents & Pass^k Trajectory Evals

## First-Principles Intuition
Real-world coding and computer-use agents operate inside sandboxes with test/DOM verification and require trajectory-level SLA evaluation.

## Core Internals
- Coding Agents: repo mapping (AST/LSP), surgical patch diffs, test-driven self-repair loops.
- Browser/Computer-Use Agents: DOM accessibility trees + VLM screenshot grounding + action verification.
- Trajectory Evals: Step tracing, Pass@k vs Pass^k consistency, fault injection (API timeouts, malformed responses).

## Key Equations & Mental Checks
- `Pass^k = P(all k independent runs succeed)`

## Industry Context
Distinguishes toy demos from enterprise agents trusted with real codebases and browsers.

## Common Interview Traps
- Measuring only Pass@1 instead of Pass^5 consistency for production workflows.

## Implementation Targets
- 15-scenario trajectory evaluator with injected tool errors measuring Pass^3 and cost/task.

## Exercises
- Ex 12.5.1: Build a 15-scenario agent benchmark with fault injection tracking completion rate, Pass^3, and token cost.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
