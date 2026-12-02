# 04.01 — Computation Graphs & Reverse-Mode Autograd Engine

## First-Principles Intuition
Backpropagation is reverse-mode AD over a dynamic DAG caching forward activations.

## Core Internals
- Forward vs reverse-mode AD complexity.
- Dynamic DAG, topological sort, Jacobian-vector rules, gradient accumulation (+=).
- Activation memory footprint during training vs inference.

## Key Equations & Mental Checks
- `dL/dx = sum_y (dL/dy) * (dy/dx)`

## Industry Context
Understanding autograd underpins custom CUDA/Triton backwards and gradient checkpointing.

## Common Interview Traps
- Forgetting += instead of = when a variable feeds two branches in a DAG.

## Implementation Targets
- Scalar + mini-Tensor Autograd engine supporting +, *, **, exp, log, tanh, relu, .backward().

## Exercises
- Ex 04.1.1: Train a 2-layer MLP on make_moons using your from-scratch Autograd engine (zero PyTorch).

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
