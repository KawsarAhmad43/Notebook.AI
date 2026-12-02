# 05.04 — Deep Transfer Learning, Contrastive SSL & Knowledge Distillation

## First-Principles Intuition
Labeling millions of images is expensive; transfer learning, self-supervised learning (SimCLR/DINO/MAE), and distillation bridge the gap.

## Core Internals
- Deep Transfer Learning: Linear Probe vs Gradual Unfreezing, Differential Learning Rates, Domain Adaptation.
- Contrastive SSL (SimCLR InfoNCE, collapse prevention), DINO (self-distillation), MAE (75% patch masking).
- Knowledge Distillation: Temperature-scaled KL over teacher soft logits.

## Key Equations & Mental Checks
- `L_KD = (1-a)*CE(y, p_s) + a*T^2*KL(p_t^T || p_s^T)`

## Industry Context
DINOv2 + linear/LoRA probes and teacher-student distillation are everyday industry patterns.

## Common Interview Traps
- Unfreezing the whole pretrained backbone at a huge learning rate on step 1, destroying pretrained features.

## Implementation Targets
- Transfer learning ablation + Teacher-Student Knowledge Distillation pipeline.

## Exercises
- Ex 05.4.1: Compare Linear Probe vs Uniform FT vs Gradual Unfreezing + Differential LR on a small dataset.
- Ex 05.4.2: Distill a pretrained teacher into a tiny CNN and benchmark latency vs accuracy.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
