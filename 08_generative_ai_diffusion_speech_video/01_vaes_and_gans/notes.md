# 08.01 — Variational Autoencoders (ELBO) & GANs (WGAN-GP)

## 1. What You Will Learn & Real ML Problem

Imagine you train a standard convolutional Autoencoder on 28x28 clothing images with a 2D bottleneck `z`. Reconstruction looks crisp. Now you want to *generate* a new shoe by picking a random point `z = [0.4, -1.2]` in that 2D space and passing it to the decoder. What comes out? Gray static and half-formed sleeves.

A standard Autoencoder has no reason to pack its latent space smoothly. It memorizes training images into isolated, jagged islands separated by empty voids. Worse, if you try to fix this by making the encoder output a distribution `N(mu, sigma^2)` and sampling `z` directly, PyTorch's autograd hits a brick wall and refuses to pass gradients back to the encoder.

Meanwhile, Generative Adversarial Networks (GANs) skip explicit probability densities altogether and pit a Generator against a Discriminator. They produce razor-sharp images, but in practice a vanilla GAN often collapses into generating the exact same image over and over (mode collapse) or suffers vanishing gradients the moment the Discriminator gets too good.

Today, **every modern latent image and video generator** (Stable Diffusion, SDXL, Flux, Sora, Veo) starts with a **KL-VAE** (often combined with a PatchGAN perceptual loss) to compress pixels `8x` spatially before diffusion ever touches them. Understanding VAEs and WGAN-GP gives you the foundation of latent generative modeling.

---

## 2. Watch It Break (Minimal Example)

Here is the classic bug when implementing a VAE: sampling directly from `torch.normal(mu, sigma)` inside the forward pass.

```python
import torch

mu = torch.tensor([0.5, -0.3], requires_grad=True)
sigma = torch.tensor([0.8, 1.2], requires_grad=True)

# BROKEN: torch.normal is a non-differentiable random node
z = torch.normal(mean=mu, std=sigma)
loss = (z ** 2).sum()
loss.backward()

print("mu.grad:", mu.grad)       # None!
print("sigma.grad:", sigma.grad) # None!
```

**Why it breaks:**
`torch.normal(mu, sigma)` draws a random sample from a C++ RNG kernel. There is no deterministic path linking `z` back to `mu` or `sigma` in the computation graph, so `loss.backward()` stops at `z` and leaves `mu.grad` and `sigma.grad` as `None` (or raises a `RuntimeError` in newer PyTorch versions if no leaf requires grad). Your encoder weights never update.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. The Reparameterization Trick

Instead of sampling *inside* the parameter path, we move the randomness outside into a fixed standard normal noise variable `eps ~ N(0, I)` and compute `z` as a deterministic, differentiable function of `mu`, `logvar`, and `eps`:

```
Formula:
  std = exp(0.5 * logvar)
  z   = mu + std * eps,    where eps ~ N(0, I)
```

Why `logvar` (`log(sigma^2)`) instead of `sigma` directly?
- Variance must be strictly positive (`sigma > 0`), whereas a neural network linear layer outputs unconstrained real numbers `(-inf, +inf)`.
- Predicting `logvar` lets the network output any real number; `exp(0.5 * logvar)` is always positive and numerically smooth.

Look at how gradients flow now:

```
   x (image)
     |
  [Encoder]
   /     \
  mu    logvar          eps ~ N(0, I)  <-- external constant leaf (no grad needed)
   \       |            /
    \    exp(0.5*logvar)
     \     |          /
      \    +---(*)---+
       \       |
        +-----(+)-----> z  ---> [Decoder] ---> x_hat ---> Loss
                                                          |
   <================== backprop flows cleanly ===========+
```

Now `dz/d(mu) = 1` and `dz/d(std) = eps`. Both `mu` and `logvar` receive clean gradients.

---

### B. The ELBO Objective (Reconstruction vs. KL Divergence)

A VAE maximizes the **Evidence Lower Bound (ELBO)** on `log p(x)`. Minimizing `-ELBO` gives two competing terms:

```
L_VAE = Reconstruction_Loss(x, x_hat) + beta * KL(q(z|x) || N(0, I))
```

1. **Reconstruction Term** (`MSE` or `BCE` summed over pixels, averaged over batch):
   Forces the decoder to reconstruct `x` accurately from `z`. If this were the only term, `sigma` would shrink to `0` and the VAE would degenerate into a standard Autoencoder with holes in latent space.

2. **KL Divergence Term** (`KL(N(mu, sigma^2) || N(0, I))`):
   For two diagonal Gaussians, the KL divergence has an exact closed form (no sampling needed):

   ```
   KL = -0.5 * sum_{j=1}^{D} (1 + logvar_j - mu_j^2 - exp(logvar_j))
   ```

   Let's plug in concrete numbers to build intuition:
   - Suppose `D = 2`, `mu = [0.0, 0.0]`, `logvar = [0.0, 0.0]` (`sigma = [1.0, 1.0]`).
     `KL = -0.5 * ((1 + 0 - 0 - 1) + (1 + 0 - 0 - 1)) = 0.0`.
     The encoder matches the prior `N(0, I)` perfectly.
   - Suppose `mu = [3.0, 0.0]`, `logvar = [-4.0, 0.0]`.
     `KL = -0.5 * ((1 - 4 - 9 - 0.018) + 0) = +6.009`.
     The KL penalty pulls `mu` back toward `0` and pushes `sigma` back toward `1`, packing all training codes smoothly into the unit ball around the origin.

3. **The `beta` Hyperparameter & Posterior Collapse:**
   - `beta = 1.0`: Standard VAE.
   - `beta > 1.0` (beta-VAE): Enforces stronger disentanglement, at the cost of blurrier reconstructions.
   - **Posterior Collapse:** If the decoder is very powerful (e.g., an autoregressive decoder) or `beta` is too high early in training, the model minimizes loss by setting `mu = 0, logvar = 0` (`KL = 0`) and ignoring `z` completely. Fix: **KL warmup** (anneal `beta` from `0 -> target` over the first few thousand steps) or **free bits** (clamp minimum KL per dimension).

---

### C. Why Stable Diffusion & Flux Use VAEs as 8x Spatial Compressors

Running attention or UNet convolutions directly on `512 x 512 x 3` RGB images (`786,432` floats per image) is prohibitively expensive (`O(N^2)` in attention).

Stable Diffusion / Flux pass the image through a pretrained **KL-VAE** with `8x` spatial downsampling (`2x` three times via strided convs) and `4` (SD 1.5/SDXL) or `16` (SD3/Flux) latent channels:

```
RGB Image:   [B, 3, 512, 512]   = 786,432 values
     |
  [VAE Encoder] (3x stride-2 downsamples)
     v
Latent z:    [B, 4,  64,  64]   =  16,384 values   (48x smaller!)
```

- High-frequency pixel details (exact textures, edges) are handled once by the VAE encoder/decoder.
- The diffusion model operates purely in the `64 x 64` semantic latent space, cutting compute and VRAM by ~48x.
- Modern VAEs (KL-VAE, VQ-VAE) are trained with **MSE + LPIPS perceptual loss + PatchGAN adversarial loss + tiny KL weight (`1e-6`)** so reconstructions stay sharp rather than blurry.

---

### D. GANs, Mode Collapse, and WGAN-GP

A vanilla GAN plays a two-player minimax game:
- **Discriminator `D(x)`** tries to output `1` for real data and `0` for fake data `G(z)`.
- **Generator `G(z)`** tries to fool `D(G(z))` into outputting `1`.

```
  z ~ N(0, I) ---> [Generator G] ---> x_fake --\
                                                +--> [Critic D] ---> score
  x_real --------------------------------------/
```

**Why vanilla GANs fail:**
1. **Vanishing Gradients:** When `D` separates real and fake distributions cleanly (common in high dimensions where real images lie on a thin manifold), `D` saturates at `1` on reals and `0` on fakes. The Jensen-Shannon divergence becomes a flat constant `log(2)`, giving `G` zero gradient.
2. **Mode Collapse:** `G` discovers one image (say, the digit "1") that fools `D` and outputs only that image regardless of `z`.

**WGAN-GP (Wasserstein GAN with Gradient Penalty):**
Instead of classifying real vs. fake with a sigmoid, the **Critic** outputs an unbounded real score `D(x) in R` approximating the **Earth-Mover (Wasserstein-1) distance**:

```
L_Critic = E[D(x_fake)] - E[D(x_real)] + lambda_gp * E[(||grad_{x_hat} D(x_hat)||_2 - 1)^2]
L_Gen    = -E[D(x_fake)]
```

Where `x_hat = alpha * x_real + (1 - alpha) * x_fake` with `alpha ~ Uniform(0, 1)` is a random straight-line interpolation between a real and a fake sample.

**Why the Gradient Penalty works:**
Wasserstein-1 duality requires `D` to be **1-Lipschitz** (its gradient norm `||grad_x D(x)||_2` cannot exceed `1` anywhere). Pushing `||grad_{x_hat} D(x_hat)||_2` toward `1` along interpolations between real and fake data keeps the Critic's slope smooth and bounded, guaranteeing informative gradients for `G` even when distributions don't overlap.

**Critical Implementation Rule:** Never use `BatchNorm` inside a WGAN-GP Critic! `BatchNorm` couples samples across the batch, which violates the per-sample independent gradient penalty `||grad_{x_hat_i} D(x_hat_i)||_2`. Use `LayerNorm`, `GroupNorm`, or `InstanceNorm` instead.

---

## 4. Code Walkthrough

Two runnable scripts live in `implementations/`:

1. **`implementations/vae_from_scratch.py`**:
   - `ConvVAE`: Downsamples `[B, 1, 28, 28]` via two `stride=2` `Conv2d` layers to `[B, 64, 7, 7]`, flattens to `3136`, and projects to `mu` and `logvar` of shape `[B, latent_dim]`.
   - `reparameterize(mu, logvar)`: Computes `std = torch.exp(0.5 * logvar)` and `mu + std * torch.randn_like(std)`.
   - `vae_loss(x, x_hat, mu, logvar, beta)`: Computes BCE/MSE reconstruction loss + closed-form KL divergence, summed over features and averaged over batch.
   - `generate_latent_grid(model)`: Sweeps a `2D` grid over `[-2.5, 2.5] x [-2.5, 2.5]` in latent space to verify smooth manifold transitions. Uses a synthetic geometric dataset (circles/crosses/bars) so it runs offline with zero downloads.

2. **`implementations/wgan_gp_pytorch.py`**:
   - `Critic`: Uses `LayerNorm` / `GroupNorm` (no `BatchNorm`!) and outputs a single unbounded scalar `[B, 1]`.
   - `compute_gradient_penalty(critic, real, fake, device)`: Samples `alpha` of shape `[B, 1, 1, 1]`, builds `interpolates = (alpha * real + (1 - alpha) * fake).requires_grad_(True)`, calls `torch.autograd.grad(..., create_graph=True, retain_graph=True)` so second-order gradients flow through the penalty during `critic_loss.backward()`, and computes `((grad_norm - 1.0) ** 2).mean()`.
   - `train_step`: Updates Critic `n_critic=5` times per Generator update.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Trade-offs at a Glance

| Model | Sample Sharpness | Mode Coverage | Training Stability | Main Role Today |
| :--- | :--- | :--- | :--- | :--- |
| **Vanilla VAE** | Blurry (MSE averages modes) | High (covers all modes) | Very stable | Latent compressor (with LPIPS+GAN) |
| **Vanilla GAN** | Sharp | Low (mode collapse) | Unstable | Legacy / specialized upscalers |
| **WGAN-GP** | Sharp | Better than vanilla GAN | Stable (needs `n_critic=5`) | Critics, perceptual Discriminators |
| **KL-VAE + PatchGAN** | Crisp | High | Stable | **SDXL / Flux / Sora latent space** |

### Common Interview Traps
1. **Backpropagating through `torch.normal(mu, sigma)`:** Fails silently (`grad=None`) or errors out. Always use `mu + exp(0.5 * logvar) * eps`.
2. **Using `BatchNorm` in a WGAN-GP Critic:** Breaks the per-sample Lipschitz constraint because `D(x_hat_i)` depends on other items in the batch. Use `LayerNorm` or `InstanceNorm`.
3. **Forgetting `create_graph=True` in `torch.autograd.grad`:** Without `create_graph=True`, the gradient penalty treats the Critic's gradients as constants, so minimizing the penalty never actually updates the Critic's weights!
4. **Averaging vs. Summing Reconstruction & KL:** If you take `F.mse_loss(..., reduction='mean')` (which divides by `B * C * H * W`) and add `kl.sum(dim=-1).mean()`, the KL term dominates by `C * H * W` (784x for MNIST!), causing instant posterior collapse. Keep both terms on the **per-sample sum** scale (or divide both by `C * H * W`).

### Practice Plan
1. Run the reference implementations:
   ```bash
   python 08_generative_ai_diffusion_speech_video/01_vaes_and_gans/implementations/vae_from_scratch.py
   python 08_generative_ai_diffusion_speech_video/01_vaes_and_gans/implementations/wgan_gp_pytorch.py
   ```
2. Complete the TODOs in `exercises/ex_01_conv_vae.py` and verify with:
   ```bash
   python 08_generative_ai_diffusion_speech_video/01_vaes_and_gans/exercises/verify_ex_01.py
   ```
