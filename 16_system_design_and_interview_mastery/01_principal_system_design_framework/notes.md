# 16.01 — The 7-Step Principal ML System Design Framework & Scale Math

## First-Principles Intuition
Staff interviews fail candidates who recite model names without scoping QPS, SLAs, labels, capacity math, and online guardrails.

## Core Internals
- 1. Scope/Constraints -> 2. Offline/Online Metrics + Guardrails -> 3. Data/Labels/Train-Serve Parity.
- 4. Baseline -> Multi-Stage Architecture -> 5. Back-of-the-Envelope Scale Math (QPS, RAM, GPUs).
- 6. Fallbacks & Feedback Loops -> 7. A/B Testing & Drift Monitoring.

## Key Equations & Mental Checks
- `GPUs_needed = ceil((QPS * T_req_gpu_s) / target_util)`

## Industry Context
Universal blueprint for Senior and Staff ML System Design interviews.

## Common Interview Traps
- Jumping straight to neural architecture before agreeing on latency SLA and success metrics.

## Implementation Targets
- Interactive capacity/GPU-fleet sizing calculator script.

## Exercises
- Ex 16.1.1: Compute full QPS, RAM, and GPU sizing for a 10k QPS vector search service and a 500 req/s 8B LLM gateway.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
