"""
Rectified Flow Matching + Classifier-Free Guidance (CFG) in PyTorch.

Demonstrates:
1. Straight-line interpolation: x_t = (1 - t) * x_0 + t * x_1  (t in [0, 1])
2. Constant velocity target: v* = x_1 - x_0
3. Class conditioning with 15% label dropout for Classifier-Free Guidance (CFG)
4. Euler ODE sampling comparing 20 steps vs 100 steps.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_two_clusters(n: int = 1024, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    """Create 2 labeled 2D clusters: class 0 at (-2, 0), class 1 at (+2, 0)."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 2, (n,), generator=g)
    centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])
    pts = centers[labels] + 0.25 * torch.randn(n, 2, generator=g)
    return pts, labels


class ConditionalFlowMLP(nn.Module):
    """Velocity network v_theta(x_t, t, c) with a null class token for CFG."""

    def __init__(self, num_classes: int = 2, hidden: int = 128) -> None:
        super().__init__()
        self.null_class = num_classes
        self.class_emb = nn.Embedding(num_classes + 1, 16)
        self.net = nn.Sequential(
            nn.Linear(2 + 16 + 16, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    @staticmethod
    def time_features(t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(8, device=t.device).float() / 8.0
        )
        args = t.view(-1, 1) * freqs.view(1, -1) * 2.0 * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(
        self, x_t: torch.Tensor, t: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        te = self.time_features(t)
        ce = self.class_emb(labels)
        return self.net(torch.cat([x_t, te, ce], dim=-1))


def flow_matching_loss(
    model: ConditionalFlowMLP,
    x_1: torch.Tensor,
    labels: torch.Tensor,
    drop_prob: float = 0.15,
) -> torch.Tensor:
    """
    Rectified Flow Matching loss:
      x_0 ~ N(0, I)  (noise at t=0)
      x_1 ~ p_data   (data at t=1)
      x_t = (1 - t) * x_0 + t * x_1
      v*  = x_1 - x_0
    """
    b = x_1.size(0)
    x_0 = torch.randn_like(x_1)
    t = torch.rand(b, device=x_1.device)

    t_view = t.view(-1, 1)
    x_t = (1.0 - t_view) * x_0 + t_view * x_1
    v_target = x_1 - x_0

    # Randomly replace class labels with null_class for CFG training
    drop_mask = torch.rand(b, device=x_1.device) < drop_prob
    cond_labels = torch.where(drop_mask, model.null_class, labels)

    v_pred = model(x_t, t, cond_labels)
    return F.mse_loss(v_pred, v_target)


@torch.no_grad()
def euler_cfg_sample(
    model: ConditionalFlowMLP,
    n_samples: int,
    target_class: int,
    num_steps: int = 20,
    cfg_weight: float = 3.0,
    device: str = "cpu",
    x_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate dx/dt = v_cfg(x_t, t, c) from t=0 (noise) to t=1 (data)."""
    model.eval()
    x = torch.randn(n_samples, 2, device=device) if x_init is None else x_init.clone()
    dt = 1.0 / num_steps

    cond = torch.full((n_samples,), target_class, device=device, dtype=torch.long)
    uncond = torch.full((n_samples,), model.null_class, device=device, dtype=torch.long)

    for step in range(num_steps):
        t = torch.full((n_samples,), step * dt, device=device)
        v_uncond = model(x, t, uncond)
        v_cond = model(x, t, cond)
        v_cfg = v_uncond + cfg_weight * (v_cond - v_uncond)
        x = x + dt * v_cfg
    return x


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    data, labels = make_two_clusters(n=1024)
    data, labels = data.to(device), labels.to(device)

    model = ConditionalFlowMLP(num_classes=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for step in range(1, 301):
        idx = torch.randint(0, len(data), (128,), device=device)
        loss = flow_matching_loss(model, data[idx], labels[idx], drop_prob=0.15)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"Step {step:03d} | Flow Matching loss = {loss.item():.4f}")

    x_init = torch.randn(256, 2, device=device)
    for steps in (20, 100):
        c0 = euler_cfg_sample(model, 256, target_class=0, num_steps=steps, cfg_weight=3.0, device=device, x_init=x_init)
        c1 = euler_cfg_sample(model, 256, target_class=1, num_steps=steps, cfg_weight=3.0, device=device, x_init=x_init)
        print(
            f"Steps={steps:3d} | class 0 mean=({c0[:,0].mean():+.2f}, {c0[:,1].mean():+.2f}) "
            f"| class 1 mean=({c1[:,0].mean():+.2f}, {c1[:,1].mean():+.2f})"
        )


if __name__ == "__main__":
    main()
