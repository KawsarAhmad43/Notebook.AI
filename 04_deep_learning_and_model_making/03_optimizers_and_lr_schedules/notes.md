# 04.03 — SGD+Momentum, Adam, AdamW & LR Schedules

## First-Principles Intuition
Adaptive moment scaling navigates ravines; decoupled weight decay (AdamW) fixes L2 shrinkage interaction with adaptive denominators.

## Core Internals
- SGD + Momentum vs RMSProp vs Adam bias correction.
- AdamW decoupled weight decay vs broken L2-in-Adam.
- Linear Warmup + Cosine Decay (or WSD Warmup-Stable-Decay) + Gradient Clipping.

## Key Equations & Mental Checks
- `w_{t+1} = w_t - lr * (m_hat / (sqrt(v_hat) + eps) + wd * w_t)`

## Industry Context
AdamW + Warmup + Cosine/WSD + grad clip 1.0 drives nearly all modern large-scale training.

## Common Interview Traps
- Applying weight decay to LayerNorm/RMSNorm gains and bias terms.

## Implementation Targets
- From-scratch AdamW step function verified numerically against torch.optim.AdamW.

## Exercises
- Ex 04.3.1: Implement AdamW from scratch and assert parameter equivalence with torch.optim.AdamW over 50 steps.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
