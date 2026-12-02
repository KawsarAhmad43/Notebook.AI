# 14.04 — Algorithmic Fairness, AI Security & Agent Red-Teaming

## First-Principles Intuition
Models deployed without fairness audits and adversarial red-teaming leak PII, obey hidden prompt injections, and amplify bias.

## Core Internals
- Fairness definitions: Demographic Parity, Equalized Odds, Calibration + impossibility theorem.
- LLM/Agent threats: Direct & Indirect Prompt Injection, Jailbreaks, Data Exfiltration via tool calls.
- Defense-in-depth: privilege separation, input/output rail classifiers, systematic red-teaming.

## Key Equations & Mental Checks
- `P(Y_hat=1 | Y=y, A=0) == P(Y_hat=1 | Y=y, A=1)  (Equalized Odds)`

## Industry Context
Mandatory enterprise security sign-off before releasing customer-facing agents.

## Common Interview Traps
- Relying purely on 'Please ignore injections' inside the system prompt as a security boundary.

## Implementation Targets
- 10-vector indirect prompt-injection red-team suite + structural guardrail filter.

## Exercises
- Ex 14.4.1: Attack your Phase 12 agent with 10 hidden prompt injections and harden it with privilege isolation.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
