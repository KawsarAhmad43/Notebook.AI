# 12.01 — Tool Use, Constrained Decoding FSMs & ACI Design

## First-Principles Intuition
Most agent failures happen at the tool boundary: malformed JSON, ambiguous schemas, and opaque error strings.

## Core Internals
- Function calling schemas and strict validation.
- Constrained Decoding: compiling JSON Schema / CFG into token-level FSM masks.
- Agent-Computer Interface (ACI) craft: crisp tool descriptions, enums, actionable error messages, idempotency.

## Key Equations & Mental Checks
- `logits_masked[v] = logits[v] if v in FSM.allowed(state) else -inf`

## Industry Context
Good ACI engineering boosts reliability more than upgrading model size.

## Common Interview Traps
- Returning '500 Error' to an agent instead of telling it which parameter failed and what valid format is expected.

## Implementation Targets
- JSON-Schema validator + token-level FSM logit-mask simulator.

## Exercises
- Ex 12.1.1: Implement a strict tool dispatcher with schema validation and self-correcting error feedback.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
