# 14.02 — Deep Learning XAI: Grad-CAM, Integrated Gradients & Attention Rollout

## First-Principles Intuition
High test accuracy can mask 'Clever Hans' shortcuts where a classifier reads hospital watermarks instead of pathology.

## Core Internals
- Why vanilla input gradients saturate/flicker.
- Grad-CAM: weighting last conv maps by pooled target gradients.
- Integrated Gradients: straight-line path integral satisfying Completeness.
- Why raw attention != explanation vs Attention Rollout.

## Key Equations & Mental Checks
- `IG_i(x) = (x_i - x'_i) * integral_0^1 (dF(x' + a(x-x')) / dx_i) da`

## Industry Context
Mandatory audit step in medical imaging and safety-critical perception.

## Common Interview Traps
- Using an inappropriate baseline x' (like black pixels when black represents valid object features) in Integrated Gradients.

## Implementation Targets
- From-scratch PyTorch Grad-CAM and Integrated Gradients implementations.

## Exercises
- Ex 14.2.1: Implement Grad-CAM and Integrated Gradients in PyTorch and catch a synthetic background shortcut.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
