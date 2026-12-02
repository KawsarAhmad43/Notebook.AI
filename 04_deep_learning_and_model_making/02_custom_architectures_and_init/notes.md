# 04.02 — Custom nn.Module Design, Activations, Init & muP Scaling

## First-Principles Intuition
Bad initialization collapses or explodes signals; Maximal Update Parametrization (muP) lets hyperparameters transfer from 50M to 70B models.

## Core Internals
- Sigmoid/Tanh saturation vs ReLU vs GELU/SiLU.
- Xavier/Glorot vs Kaiming/He variance math + 1/sqrt(2L) residual scaling.
- Custom nn.Module composition and shape assertions.
- muP (Maximal Update Parametrization) width-scaling intuition.

## Key Equations & Mental Checks
- `Var(W) = 2 / fan_in  (Kaiming ReLU)`

## Industry Context
Frontier labs use muP so they can tune LR on a cheap 40M proxy model and transfer directly to multi-billion scale.

## Common Interview Traps
- Scaling hidden width 4x while keeping the same Standard Parametrization learning rate.

## Implementation Targets
- 30-layer activation/gradient variance monitor + custom residual MLP block.

## Exercises
- Ex 04.2.1: Compare signal variance across 30 layers under N(0,1) vs Kaiming init.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
