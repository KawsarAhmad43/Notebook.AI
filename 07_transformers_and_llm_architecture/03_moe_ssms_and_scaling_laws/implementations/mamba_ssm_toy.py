"""
07.03 — Minimal Selective State-Space Model (Mamba-style) & Scaling Laws Calculator.

Run directly:
    python mamba_ssm_toy.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSMBlock(nn.Module):
    """Minimal Selective SSM (S6) block demonstrating O(1) per-token state recurrence."""

    def __init__(self, d_model: int, d_state: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Project input x to (dt, B, C) -> selective!
        self.x_proj = nn.Linear(d_model, d_model + 2 * d_state, bias=False)
        # Negative log-diagonal A ensures stability (decaying state)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_model, 1))
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D)
        Returns:
            y: (B, T, D)
        """
        B_batch, T, D = x.shape
        proj = self.x_proj(x)  # (B, T, D + 2*N)
        dt_raw, B_sel, C_sel = torch.split(proj, [D, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt_raw)  # positive step size (B, T, D)

        A = -torch.exp(self.A_log)  # (D, N), strictly negative
        h = torch.zeros(B_batch, D, self.d_state, device=x.device, dtype=x.dtype)
        ys = []

        for t in range(T):
            dt_t = dt[:, t, :].unsqueeze(-1)  # (B, D, 1)
            A_bar = torch.exp(dt_t * A.unsqueeze(0))  # (B, D, N)
            B_bar = dt_t * B_sel[:, t, :].unsqueeze(1)  # (B, D, N)
            x_t = x[:, t, :].unsqueeze(-1)  # (B, D, 1)

            h = A_bar * h + B_bar * x_t
            y_t = torch.sum(h * C_sel[:, t, :].unsqueeze(1), dim=-1)  # (B, D)
            ys.append(y_t + self.D * x[:, t, :])

        return torch.stack(ys, dim=1)


def training_flops(n_active_params: float, n_tokens: float) -> float:
    """FLOPs_train ~ 6 * N_active * D_tokens."""
    return 6.0 * n_active_params * n_tokens


def print_scaling_table() -> None:
    models = [
        ("Chinchilla-70B (Compute-Optimal)", 70e9, 1.4e12),
        ("Llama-3-8B (Inference-Optimal)", 8e9, 15.0e12),
        ("DeepSeek-V3 (MoE 37B active / 671B total)", 37e9, 14.8e12),
    ]
    print("Scaling Laws Comparison (FLOPs ~ 6 * N_active * D_tokens)")
    print("-" * 78)
    for name, n_act, d_tok in models:
        flops = training_flops(n_act, d_tok)
        ratio = d_tok / n_act
        print(f"{name:<42} | D/N={ratio:6.1f}x | FLOPs={flops:.2e}")


if __name__ == "__main__":
    torch.manual_seed(0)
    ssm = SelectiveSSMBlock(d_model=32, d_state=8)
    x = torch.randn(2, 20, 32)
    y = ssm(x)
    assert y.shape == x.shape
    print("SelectiveSSMBlock output shape OK:", tuple(y.shape))
    print_scaling_table()
