# 12.02 — ReAct, Plan-and-Execute, Reflexion & Workflows vs Agents

## First-Principles Intuition
Frameworks obscure simple control loops. Knowing when to use a deterministic DAG workflow vs an autonomous loop prevents runaway latency.

## Core Internals
- Deterministic Workflows vs Autonomous Agents.
- ReAct (Reason -> Act -> Observe) with loop detection and step/cost budgets.
- Plan-and-Execute, Reflexion (episodic self-critique), and Tree-of-Thoughts.

## Key Equations & Mental Checks
- `P_trajectory_ok = prod_{t=1}^T p_step_t`

## Industry Context
Top agent teams write their core loop directly before reaching for heavy frameworks.

## Common Interview Traps
- Putting an open-ended ReAct loop on a deterministic 3-step pipeline where latency/cost explodes.

## Implementation Targets
- Framework-free pure-Python ReAct + Reflexion agent with 4 tools and loop detection.

## Exercises
- Ex 12.2.1: Build a pure-Python ReAct agent with SQLite, sandboxed Python eval, file search, and loop guardrails.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
