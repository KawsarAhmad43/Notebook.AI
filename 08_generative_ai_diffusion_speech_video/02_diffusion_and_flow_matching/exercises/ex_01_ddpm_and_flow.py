"""
Exercise 08.2.1: DDPM Forward Noising, DDIM Step, Flow Matching & CFG

Complete the 4 TODOs below, then run:
    python 08_generative_ai_diffusion_speech_video/02_diffusion_and_flow_matching/exercises/verify_ex_01.py
"""

import torch
import torch.nn.functional as F


def q_sample(
    x_0: torch.Tensor,
    t: torch.Tensor,
    alpha_bars: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """
    TODO 1: Closed-form DDPM forward noising.
      x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
    Hint:
      - alpha_bars[t] has shape [B]. Reshape to [B, 1] (or broadcastable to x_0.shape)
        before multiplying with x_0 and noise.
    """
    raise NotImplementedError("TODO 1: implement q_sample")


def ddim_step(
    x_t: torch.Tensor,
    eps_hat: torch.Tensor,
    ab_t: torch.Tensor,
    ab_prev: torch.Tensor,
) -> torch.Tensor:
    """
    TODO 2: Deterministic DDIM step (eta=0) from t to t_prev.
    Hint:
      1. Estimate clean sample: x0_hat = (x_t - sqrt(1 - ab_t) * eps_hat) / sqrt(ab_t)
      2. Compute next state:   x_prev = sqrt(ab_prev) * x0_hat + sqrt(1 - ab_prev) * eps_hat
      3. Return x_prev.
    """
    raise NotImplementedError("TODO 2: implement ddim_step")


def flow_matching_target_and_xt(
    x_0: torch.Tensor, x_1: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    TODO 3: Rectified Flow Matching interpolation and velocity target.
    x_0 is noise at t=0, x_1 is data at t=1. t has shape [B].
    Return (x_t, v_target).
    Hint:
      - Reshape t to [B, 1] (or broadcast to x_0.ndim).
      - x_t = (1 - t) * x_0 + t * x_1
      - v_target = x_1 - x_0
    """
    raise NotImplementedError("TODO 3: implement flow_matching_target_and_xt")


def apply_cfg(
    pred_uncond: torch.Tensor, pred_cond: torch.Tensor, w: float
) -> torch.Tensor:
    """
    TODO 4: Classifier-Free Guidance extrapolation:
      eps_hat = eps_uncond + w * (eps_cond - eps_uncond)
    """
    raise NotImplementedError("TODO 4: implement apply_cfg")
