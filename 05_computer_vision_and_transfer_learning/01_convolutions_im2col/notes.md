# 05.01 — Conv2d via im2col, Receptive Fields & Depthwise Convs

## First-Principles Intuition
Convolutions encode local translation equivariance; GPUs lower them into fast BLAS matrix multiplication via im2col.

## Core Internals
- Output shape math, padding, stride, dilation, and effective receptive field.
- im2col + GEMM lowering.
- 1x1 channel mixing and Depthwise Separable Convs (MobileNet efficiency).

## Key Equations & Mental Checks
- `H_out = floor((H + 2P - D*(K-1) - 1)/S) + 1`

## Industry Context
Core to edge vision, custom kernels, and ViT/VLM patch embedding layers.

## Common Interview Traps
- Confusing parameter count with FLOPs in convolutions (1x1 early layers vs late spatial layers).

## Implementation Targets
- From-scratch NumPy Conv2d forward via im2col matching torch.nn.Conv2d.

## Exercises
- Ex 05.1.1: Implement im2col Conv2d in NumPy and pass np.allclose against PyTorch.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
