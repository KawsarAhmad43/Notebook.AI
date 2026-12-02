# 12.04 — Multi-Agent State Machines, MCP & A2A Protocols

## First-Principles Intuition
Scaling to multi-role autonomous workflows requires durable state machines, human approvals, and standard tool/agent protocols.

## Core Internals
- Orchestration patterns: Router, Supervisor, Swarm/Blackboard, Evaluator-Optimizer.
- Stateful Graph Runtime: typed shared state, conditional edges, checkpoints, HITL pause/resume.
- Model Context Protocol (MCP) for standardized tools/resources + Agent-to-Agent (A2A) interoperability.

## Key Equations & Mental Checks
- `State_{t+1} = Reduce(State_t, Node_i(State_t))`

## Industry Context
Underpins LangGraph, CrewAI, Antigravity, and enterprise multi-agent platforms.

## Common Interview Traps
- Spawning 6 chatty agents that pass unstructured prose back and forth instead of typed state handoffs.

## Implementation Targets
- From-scratch mini stateful graph runtime (checkpoints + HITL) + working MCP tool server.

## Exercises
- Ex 12.4.1: Build a mini stateful graph runtime wiring Researcher -> Coder -> Critic with HITL pause.
- Ex 12.4.2: Build a working MCP server exposing tools and connect a client agent.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
