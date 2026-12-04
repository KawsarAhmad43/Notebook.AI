# 08.02 — Diffusion Models (DDPM, DDIM, LDM, CFG & Flow Matching)

## 1. What You Will Learn & Real ML Problem

VAEs blur fine details because pixel-level MSE averages over uncertain futures; GANs produce sharp images but suffer mode collapse when modeling diverse scenes. How do systems like Stable Diffusion, Midjourney, Imagen, Flux, and Sora generate photorealistic, high-diversity images and video from text?

Instead of jumping from pure Gaussian noise to a 1024x1024 image in one forward pass, **Diffusion Models** break generation into many small, tractable denoising steps. **Latent Diffusion (LDM)** runs those steps inside a compressed 8x VAE latent space. **Classifier-Free Guidance (CFG)** steers generation tightly toward your prompt. And **Rectified Flow Matching** straightens the curved denoising path so models like Flux and SD3 generate crisp images in 4–20 steps instead of 1,000.

---

## 2. Watch It Break (Minimal Example)

Here are two bugs that immediately ruin diffusion sampling in practice: cranking CFG weight `w` too high (`w > 12`), or forgetting to broadcast `alpha_bar_t` when noising a batch.

```python
import torch

eps_uncond = torch.tensor([0.10, -0.20])
eps_cond   = torch.tensor([0.60,  0.40])

# BROKEN: CFG scale w=25.0 amplifies the difference by 25x!
w = 25.0
eps_hat = eps_uncond + w * (eps_cond - eps_uncond)
print("Overshot noise:", eps_hat)  # tensor([12.60, 14.80]) -> std >> 1.0!
```

**Why it breaks:**
The denoiser expects latent values and predicted noise to have roughly unit variance (`std ~ 1.0`). When `w = 25.0`, the extrapolated step `eps_uncond + w * (eps_cond - eps_uncond)` pushes the latent far outside the `[-3, +3]` Gaussian range. Clamping or decoding that blown-up latent produces **oversaturated, neon, "fried" artifacts** with crushed blacks and blown highlights.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Closed-Form Forward Noising (DDPM)

Given a clean sample `x_0` (either pixels or VAE latents `[B, C, H, W]`), we define a small noise schedule `beta_1, ..., beta_T` (e.g., `beta_1 = 1e-4` to `beta_T = 0.02` for `T = 1000`). Let:

```
alpha_t     = 1 - beta_t
alpha_bar_t = prod_{s=1}^{t} alpha_s    (cumulative signal survival)
```

Because sums of Gaussians are Gaussian, we do **not** need to loop `t` times during training. We jump directly to any step `t` in `O(1)`:

```
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,    eps ~ N(0, I)
```

Notice the variance preservation: `(sqrt(alpha_bar_t))^2 + (sqrt(1 - alpha_bar_t))^2 = 1`.
Let's check concrete numbers for `T = 1000`:
- `t = 0`: `alpha_bar_0 ~ 0.9999` -> `x_0` is 99.99% signal, 0.01% noise.
- `t = 500`: `alpha_bar_500 ~ 0.08` -> `x_500 = 0.28 * x_0 + 0.96 * eps` (mostly noise).
- `t = 999`: `alpha_bar_999 ~ 0.00004` -> `x_999 ~ 0.006 * x_0 + 1.0 * eps` (pure `N(0, I)`).

---

### B. Noise (`eps`) vs. `v`-Prediction

A denoising network `f_theta(x_t, t)` can predict:
1. **`eps`-prediction (DDPM default):** Predict the added noise `eps`. Loss = `||eps - eps_theta(x_t, t)||^2`.
   - *Limitation:* Near `t = T` (`alpha_bar -> 0`), recovering `x_0 = (x_t - sqrt(1 - alpha_bar) * eps_hat) / sqrt(alpha_bar)` divides by tiny `sqrt(alpha_bar)`, amplifying tiny errors.
2. **`v`-prediction (Imagen / SD 2.1 / SVD):** Predict the velocity `v`:
   ```
   v = sqrt(alpha_bar_t) * eps - sqrt(1 - alpha_bar_t) * x_0
   ```
   At `t = 0` (`alpha_bar = 1`), `v = eps`. At `t = T` (`alpha_bar = 0`), `v = -x_0`. The target smoothly transitions between predicting noise and predicting `-x_0`, keeping gradients balanced at all noise levels.

---

### C. DDPM Stochastic vs. DDIM Deterministic Sampling

- **DDPM Reverse Step (`1000` steps):** Estimates the mean `mu_theta(x_t, t)` and adds fresh random noise `sigma_t * z` at every step. High quality, but slow (1,000 neural network forward passes).
- **DDIM (Denoising Diffusion Implicit Models):** Treats denoising as a deterministic ODE. From `(x_t, eps_hat)`, it first estimates the clean image:
  ```
  x0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps_hat) / sqrt(alpha_bar_t)
  ```
  Then it jumps directly to any earlier timestep `t_prev` (e.g., `1000 -> 980 -> 960 -> ... -> 0`, just 50 steps):
  ```
  x_{t_prev} = sqrt(alpha_bar_{t_prev}) * x0_hat + sqrt(1 - alpha_bar_{t_prev}) * eps_hat
  ```
  Because DDIM is deterministic (with `eta = 0`), the same initial noise `x_T` always produces the same image, and you can even invert a real image back to `x_T` for editing.

---

### D. Latent Diffusion, UNet vs. DiT, Cross-Attention & LoRA

```
Text Prompt ("a red fox") ---> [CLIP / T5 Text Encoder] ---> Text Tokens [B, 77, D_txt]
                                                                    | (K, V)
Noise z_T [B, 4, 64, 64] ---> [UNet or DiT Denoiser] <--------------+ Cross-Attention
                                 | (repeats 20-50 steps)
                                 v
Clean Latent z_0 [B, 4, 64, 64] ---> [Frozen VAE Decoder] ---> Image [B, 3, 512, 512]
```

- **UNet:** Multi-scale conv blocks with residual connections + spatial self-attention + cross-attention (`Q` from image features `[B, H*W, D]`, `K, V` from text tokens `[B, 77, D_txt]`).
- **DiT (Diffusion Transformer — SD3, Flux, Sora):** Patchifies the latent `[B, 4, 64, 64]` into `2x2` patches (`1024` tokens) and processes them with standard Transformer blocks. Timestep `t` and pooled text embeddings inject scale/shift/gate parameters via **AdaLN-Zero** (Adaptive LayerNorm). DiT scales much more cleanly with compute than UNets.
- **Diffusion LoRA:** Freezes the base UNet/DiT weights `W` and injects low-rank adapters `W + (alpha / r) * B @ A` (`r = 4..32`) onto the attention projections (`W_q, W_k, W_v, W_o`), allowing fast style/character fine-tuning in 15–50 MB checkpoints.

---

### E. Classifier-Free Guidance (CFG)

During training, we randomly drop the text conditioning `c` to a null token `""` 10–15% of the time so the same model learns both `eps_cond = f(x_t, t, c)` and `eps_uncond = f(x_t, t, "")`.

At inference, we run both (batched together as `2 * B`) and extrapolate away from the unconditional prediction:

```
eps_hat = eps_uncond + w * (eps_cond - eps_uncond)
```

- `w = 1.0`: Standard conditional sampling (often ignores subtle prompt details).
- `w = 5.0 - 7.5`: Sweet spot for sharp prompt adherence.
- `w > 12.0`: Oversaturated, fried colors.

---

### F. Rectified Flow Matching (Straight Paths in 4–20 Steps)

DDPM follows curved probability-flow paths because `sqrt(alpha_bar_t)` and `sqrt(1 - alpha_bar_t)` trace a quarter-circle arc. Curved paths require small step sizes.

**Rectified Flow Matching** defines a straight line between pure noise `x_0 ~ N(0, I)` and data `x_1 ~ p_data` for continuous time `t in [0, 1]`:

```
Interpolation:   x_t = (1 - t) * x_0 + t * x_1
Target Velocity: v*  = d(x_t)/dt = x_1 - x_0
Loss:            E_{t, x_0, x_1} [ || v_theta(x_t, t) - (x_1 - x_0) ||^2 ]
```

At inference, start at `x_0 ~ N(0, I)` and integrate with simple Euler steps (`dt = 1 / N_steps`):

```
x_{t + dt} = x_t + dt * v_theta(x_t, t)
```

Because trajectories are nearly straight lines, Euler integration stays accurate even with **4 to 20 steps** instead of 1,000!

```
DDPM (curved path, needs ~50-1000 steps):     Flow Matching (straight path, 4-20 steps):
  Noise o ~~~                                   Noise o ---------------------> Data *
             ~~~                                           (constant velocity v = x_1 - x_0)
                ~~~> Data *
```

---

## 4. Code Walkthrough

1. **`implementations/ddpm_from_scratch.py`**:
   - `cosine_or_linear_schedule(T)`: Builds `beta`, `alpha`, and `alpha_bar` tensors of shape `[T]`.
   - `q_sample(x_0, t, alpha_bar, noise)`: Computes closed-form `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps` with proper `[B, 1]` broadcasting.
   - `ddpm_sample` and `ddim_sample`: Implements both the 100-step stochastic reverse loop and a 20-step deterministic DDIM sampler on a 2D spiral/ring manifold.
   - `eps_to_v` / `v_to_eps_and_x0`: Shows exact conversion between `eps`-prediction and `v`-prediction.

2. **`implementations/flow_matching_cfg.py`**:
   - `ConditionalFlowMLP`: Sinusoidal time embedding + class embedding (`num_classes + 1`, where the extra index is the null/unconditional token for CFG).
   - `flow_matching_loss`: Samples `t ~ Uniform(0, 1)`, builds `x_t = (1 - t) * x_0 + t * x_1`, and trains against `v_target = x_1 - x_0` with 15% label dropout.
   - `euler_cfg_sample`: Integrates `x_{t+dt} = x_t + dt * v_cfg` at 20 steps vs 100 steps and prints distribution statistics (mean/std/nearest-mode distance) to compare sample quality.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Trade-offs at a Glance

| Method | Training Target | Typical Inference Steps | Conditioning | Used In |
| :--- | :--- | :--- | :--- | :--- |
| **DDPM** | `eps` | 250 – 1,000 | Cross-Attn | Early diffusion |
| **DDIM** | `eps` or `v` | 20 – 50 | CFG | SD 1.5, SDXL |
| **Rectified Flow** | `v = x_1 - x_0` | 4 – 28 | CFG / Guidance-distilled | **SD3, Flux, Sora, Veo** |

### Common Interview Traps
1. **Setting CFG weight `w > 12`:** Causes oversaturated, fried artifacts because the extrapolated vector exceeds unit variance. (Fix: keep `w` in `3.5–7.5`, or use CFG rescaling / dynamic thresholding).
2. **Batching CFG incorrectly:** Running conditional and unconditional passes with different initial noise `x_T` or different timesteps `t`. Both branches must share the exact same `x_t` and `t`.
3. **Confusing `t` convention in Flow Matching:** Some papers define `t=0` as noise and `t=1` as data (`x_t = (1-t)x_0 + t x_1`, `v = x_1 - x_0`), while others (like SD3) define `t=0` as data and `t=1` as noise (`x_t = (1-t)x_0 + t eps`, `v = eps - x_0`). Always check which direction `dt` integrates!

### Practice Plan
1. Run the reference scripts:
   ```bash
   python 08_generative_ai_diffusion_speech_video/02_diffusion_and_flow_matching/implementations/ddpm_from_scratch.py
   python 08_generative_ai_diffusion_speech_video/02_diffusion_and_flow_matching/implementations/flow_matching_cfg.py
   ```
2. Complete the TODOs in `exercises/ex_01_ddpm_and_flow.py` and verify with:
   ```bash
   python 08_generative_ai_diffusion_speech_video/02_diffusion_and_flow_matching/exercises/verify_ex_01.py
   ```
