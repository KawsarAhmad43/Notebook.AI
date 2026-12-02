# 08.01 — Variational Autoencoders (ELBO) & GANs (WGAN-GP)

## First-Principles Intuition
VAEs learn smooth latent manifolds via variational inference; GANs learn sharp distributions via adversarial discriminators.

## Core Internals
- ELBO = Reconstruction - beta * KL(q(z|x) || N(0,I)) and the Reparameterization Trick.
- GAN minimax game, mode collapse, and Wasserstein GP stability.
- Why VAEs serve as 8x spatial latent compressors inside Stable Diffusion and Flux.

## Key Equations & Mental Checks
- `z = mu + sigma * eps,   eps ~ N(0, I)`

## Industry Context
Every latent image and video generator starts by compressing pixels through a VAE/VQ-VAE.

## Common Interview Traps
- Attempting to backprop directly through torch.normal(mu, sigma) without reparameterization.

## Implementation Targets
- Convolutional VAE on Fashion-MNIST/MNIST with latent space interpolation.

## Exercises
- Ex 08.1.1: Implement a Conv-VAE in PyTorch and generate smooth 2D latent manifold grids.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
