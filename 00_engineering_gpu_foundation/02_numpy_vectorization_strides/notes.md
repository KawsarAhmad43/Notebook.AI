# 00.02 — NumPy Memory Layout, Strides, Broadcasting & einsum

## First-Principles Intuition
Python loops interpret bytecode per element. Vectorized ops push execution into contiguous C/SIMD loops for 50x-500x speedups.

## Core Internals
- Row-major (C) vs column-major (F) buffers and L1/L2 cache locality.
- Stride arithmetic: why transpose and slicing are O(1) zero-copy views.
- Broadcasting alignment rules and silent intermediate RAM blowup.
- einsum contraction notation.

## Key Equations & Mental Checks
- `offset(i,j) = i*stride[0] + j*stride[1]`
- `||x-y||^2 = ||x||^2 + ||y||^2 - 2 x^T y`

## Industry Context
Careless 3D broadcasting silently OOMs production batch jobs.

## Common Interview Traps
- Creating a (5000, 5000, 512) float32 temp tensor (51 GB) instead of algebraic expansion (100 MB).

## Implementation Targets
- Pairwise L2, cosine similarity, and softmax via broadcasting and einsum benchmarked against loops.

## Exercises
- Ex 00.2.1: Compare 3D broadcasting vs algebraic expansion for 5000x256 L2 distance.
- Ex 00.2.2: Express batch matmul, trace, outer product, and QK^T in einsum.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
