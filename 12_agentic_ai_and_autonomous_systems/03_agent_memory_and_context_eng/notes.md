# 12.03 — Agent Memory & Context Engineering

## First-Principles Intuition
Verbose tool outputs rot the attention window and burn KV-cache budget. Context engineering keeps only high-signal state.

## Core Internals
- Working Memory (active window + compaction) vs Episodic Memory (past trajectories) vs Semantic Memory (user/domain facts).
- Subagent context isolation: keeping raw noisy logs out of the main coordinator.
- KV-Prefix Caching alignment: immutable system/tool prefix before dynamic turns.

## Key Equations & Mental Checks
- `Cache_Hit_Ratio = prefix_tokens / total_input_tokens`

## Industry Context
Prefix cache alignment cuts agent API/GPU costs by 50%-85%.

## Common Interview Traps
- Mutating system prompt timestamps or tool ordering on every turn, busting KV-prefix cache.

## Implementation Targets
- Token-budgeted context compactor + persistent episodic trajectory memory store.

## Exercises
- Ex 12.3.1: Implement sliding compaction + episodic memory retrieval reducing token cost by >40% across a 20-turn task.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
