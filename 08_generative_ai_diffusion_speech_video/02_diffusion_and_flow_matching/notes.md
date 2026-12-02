# 08.02 — Diffusion Models (DDPM, DDIM, LDM, CFG & Flow Matching)

## First-Principles Intuition
Iterative denoising converts pure Gaussian noise into high-resolution media; Flow Matching straightens trajectories for 4-20 step generation.

## Core Internals
- Closed-form forward noising x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) eps.
- Noise vs v-prediction; DDIM deterministic sampling; UNet vs Diffusion Transformer (DiT).
- Latent Diffusion + Cross-Attention text conditioning + Diffusion LoRA.
- Classifier-Free Guidance (CFG) and Rectified Flow Matching (x_t = (1-t)x_0 + t x_1).

## Key Equations & Mental Checks
- `eps_hat = eps_uncond + w * (eps_cond - eps_uncond)`

## Industry Context
Core engine behind Stable Diffusion, Flux, Midjourney, Imagen, and Veo/Sora.

## Common Interview Traps
- Setting CFG weight w too high (>12), causing oversaturated, fried artifacts.

## Implementation Targets
- From-scratch DDPM + Rectified Flow Matching sampler on 2D manifolds / MNIST.

## Exercises
- Ex 08.2.1: Implement DDPM and Flow Matching from scratch in PyTorch and compare sample quality at 20 vs 100 steps.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
