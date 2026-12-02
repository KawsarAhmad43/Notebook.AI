# 01.03 — Jacobians, Hessians, Conditioning & SVD

## First-Principles Intuition
Deep networks transform vectors through sequences of Jacobians; singular values govern gradient explosion, LoRA low-rank structure, and PCA.

## Core Internals
- Vector/matrix derivatives and chain rule via Jacobian-Vector Products (JVP/VJP).
- Hessian eigenvalues, curvature, and condition number kappa = sigma_max / sigma_min.
- Singular Value Decomposition A = U Sigma V^T: low-rank approximation (Eckart-Young theorem) and pseudoinverse.

## Key Equations & Mental Checks
- `A_k = sum_{i=1}^k sigma_i u_i v_i^T`
- `kappa(A) = sigma_max / sigma_min`

## Industry Context
LoRA, PCA, LSA, and ill-conditioned regression debugging all trace directly back to singular value spectra.

## Common Interview Traps
- Computing explicit full Jacobians in high dimensions instead of VJP/HVP.

## Implementation Targets
- Low-rank SVD matrix compression + ill-conditioned linear system solver comparison.

## Exercises
- Ex 01.3.1: Compress a weight matrix via truncated SVD and measure rank vs reconstruction error and downstream accuracy.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
