"""
From-scratch DDPM + DDIM + v-prediction on a 2D ring manifold in PyTorch.

Demonstrates:
1. Closed-form forward noising q_sample(x_0, t, eps).
2. v-prediction conversion helpers.
3. Stochastic DDPM reverse sampling vs deterministic DDIM strided sampling.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_2d_ring(n: int = 1024, radius: float = 2.0, seed: int = 0) -> torch.Tensor:
    """Generate 2D points on a noisy ring of given radius."""
    g = torch.Generator().manual_seed(seed)
    angles = torch.rand(n, generator=g) * 2.0 * math.pi
    pts = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1) * radius
    pts = pts + 0.08 * torch.randn(pts.shape, generator=g)
    return pts


def linear_beta_schedule(
    T: int = 100, beta_start: float = 1e-4, beta_end: float = 0.05
) -> dict[str, torch.Tensor]:
    betas = torch.linspace(beta_start, beta_end, T)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return {"betas": betas, "alphas": alphas, "alpha_bars": alpha_bars}


def q_sample(
    x_0: torch.Tensor,
    t: torch.Tensor,
    alpha_bars: torch.Tensor,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Closed-form forward process:
      x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
    """
    if noise is None:
        noise = torch.randn_like(x_0)
    ab_t = alpha_bars[t].view(-1, 1)  # broadcast [B, 1] against [B, D]
    x_t = torch.sqrt(ab_t) * x_0 + torch.sqrt(1.0 - ab_t) * noise
    return x_t, noise


def eps_to_v(x_0: torch.Tensor, eps: torch.Tensor, ab_t: torch.Tensor) -> torch.Tensor:
    """Convert (x_0, eps) into velocity v = sqrt(ab) * eps - sqrt(1 - ab) * x_0."""
    return torch.sqrt(ab_t) * eps - torch.sqrt(1.0 - ab_t) * x_0


def v_to_eps_and_x0(
    x_t: torch.Tensor, v: torch.Tensor, ab_t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover (eps, x_0) from noisy x_t and predicted velocity v."""
    sqrt_ab = torch.sqrt(ab_t)
    sqrt_one_minus_ab = torch.sqrt(1.0 - ab_t)
    x_0 = sqrt_ab * x_t - sqrt_one_minus_ab * v
    eps = sqrt_ab * v + sqrt_one_minus_ab * x_t
    return eps, x_0


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TinyDenoiser(nn.Module):
    """MLP epsilon-predictor for 2D points."""

    def __init__(self, time_dim: int = 32, hidden: int = 128) -> None:
        super().__init__()
        self.time_emb = SinusoidalTimeEmb(time_dim)
        self.net = nn.Sequential(
            nn.Linear(2 + time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        return self.net(torch.cat([x_t, te], dim=-1))


@torch.no_grad()
def ddpm_sample(
    model: nn.Module,
    n_samples: int,
    schedule: dict[str, torch.Tensor],
    device: str = "cpu",
) -> torch.Tensor:
    """Full T-step stochastic DDPM reverse sampling."""
    betas = schedule["betas"].to(device)
    alphas = schedule["alphas"].to(device)
    alpha_bars = schedule["alpha_bars"].to(device)
    T = len(betas)

    x = torch.randn(n_samples, 2, device=device)
    for t_idx in reversed(range(T)):
        t = torch.full((n_samples,), t_idx, device=device, dtype=torch.long)
        eps_hat = model(x, t)

        alpha_t = alphas[t_idx]
        ab_t = alpha_bars[t_idx]
        beta_t = betas[t_idx]

        mean = (1.0 / torch.sqrt(alpha_t)) * (
            x - (beta_t / torch.sqrt(1.0 - ab_t)) * eps_hat
        )
        if t_idx > 0:
            x = mean + torch.sqrt(beta_t) * torch.randn_like(x)
        else:
            x = mean
    return x


@torch.no_grad()
def ddim_sample(
    model: nn.Module,
    n_samples: int,
    schedule: dict[str, torch.Tensor],
    num_steps: int = 20,
    eta: float = 0.0,
    device: str = "cpu",
    x_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic (eta=0) strided DDIM sampler."""
    alpha_bars = schedule["alpha_bars"].to(device)
    T = len(alpha_bars)
    timesteps = torch.linspace(T - 1, 0, num_steps, dtype=torch.long, device=device)

    x = torch.randn(n_samples, 2, device=device) if x_init is None else x_init.clone()
    for i, t_idx in enumerate(timesteps):
        t = torch.full((n_samples,), int(t_idx), device=device, dtype=torch.long)
        eps_hat = model(x, t)

        ab_t = alpha_bars[t_idx]
        x0_hat = (x - torch.sqrt(1.0 - ab_t) * eps_hat) / torch.sqrt(ab_t)

        if i == len(timesteps) - 1:
            x = x0_hat
            break

        t_prev = timesteps[i + 1]
        ab_prev = alpha_bars[t_prev]
        sigma = (
            eta
            * torch.sqrt((1.0 - ab_prev) / (1.0 - ab_t))
            * torch.sqrt(1.0 - ab_t / ab_prev)
        )
        dir_xt = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma ** 2, min=0.0)) * eps_hat
        noise = sigma * torch.randn_like(x) if eta > 0 else 0.0
        x = torch.sqrt(ab_prev) * x0_hat + dir_xt + noise
    return x


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    T = 100
    schedule = linear_beta_schedule(T=T)
    alpha_bars = schedule["alpha_bars"].to(device)
    data = make_2d_ring(n=1024, radius=2.0).to(device)

    model = TinyDenoiser().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for step in range(1, 301):
        idx = torch.randint(0, len(data), (128,), device=device)
        x_0 = data[idx]
        t = torch.randint(0, T, (128,), device=device)
        x_t, eps = q_sample(x_0, t, alpha_bars)

        eps_hat = model(x_t, t)
        loss = F.mse_loss(eps_hat, eps)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 100 == 0:
            print(f"Step {step:03d} | DDPM eps-loss = {loss.item():.4f}")

    samples_ddpm = ddpm_sample(model, 512, schedule, device=device)
    samples_ddim = ddim_sample(model, 512, schedule, num_steps=20, eta=0.0, device=device)
    print(f"DDPM (100 steps) radius mean={samples_ddpm.norm(dim=-1).mean():.2f} (target 2.00)")
    print(f"DDIM ( 20 steps) radius mean={samples_ddim.norm(dim=-1).mean():.2f} (target 2.00)")


if __name__ == "__main__":
    main()
