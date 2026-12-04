"""
Production PyTorch patterns:
1. Custom nn.Module composition (SwiGLUBlock + ResidualMLP) with explicit shape checks.
2. Kaiming/Xavier init + 1/sqrt(2L) residual output projection scaling.
3. muP (Maximal Update Parametrization) parameter-group LR scaling helper.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:

    class SwiGLUBlock(nn.Module):
        """Modern Transformer-style gated MLP residual block: x + W_out(SiLU(W_gate x) * (W_up x))."""

        def __init__(self, d_model: int, hidden_mult: int = 4, num_layers: int = 12) -> None:
            super().__init__()
            d_hidden = d_model * hidden_mult
            self.d_model = d_model
            self.norm = nn.RMSNorm(d_model) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d_model)
            self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
            self.w_up = nn.Linear(d_model, d_hidden, bias=False)
            self.w_out = nn.Linear(d_hidden, d_model, bias=False)
            # Mark output projection for 1/sqrt(2L) residual scaling
            self.w_out._is_residual_proj = True  # type: ignore[attr-defined]
            self.num_layers = num_layers

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert x.shape[-1] == self.d_model, f"Expected last dim {self.d_model}, got {x.shape}"
            h = self.norm(x)
            gated = F.silu(self.w_gate(h)) * self.w_up(h)
            return x + self.w_out(gated)

    class ResidualMLP(nn.Module):
        """Custom Residual MLP with Kaiming/Xavier init and 1/sqrt(2L) residual scaling."""

        def __init__(self, d_in: int, d_model: int, d_out: int, num_layers: int = 12) -> None:
            super().__init__()
            self.num_layers = num_layers
            self.in_proj = nn.Linear(d_in, d_model)
            self.blocks = nn.ModuleList(
                [SwiGLUBlock(d_model=d_model, num_layers=num_layers) for _ in range(num_layers)]
            )
            self.out_norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, d_out, bias=False)
            self.apply(self._init_weights)

        def _init_weights(self, module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                std = 1.0 / math.sqrt(module.in_features)
                if getattr(module, "_is_residual_proj", False):
                    std = std / math.sqrt(2.0 * self.num_layers)
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            for block in self.blocks:
                h = block(h)
            return self.head(self.out_norm(h))

    def get_mup_param_groups(
        model: ResidualMLP, base_lr: float, width_mult: float
    ) -> List[Dict[str, Any]]:
        """
        muP AdamW LR scaling:
        - Input projection (fixed d_in -> scaled d_model): LR = base_lr
        - Hidden layers (scaled -> scaled): LR = base_lr / width_mult
        - Output head (scaled d_model -> fixed d_out): LR = base_lr / width_mult
        """
        input_params, hidden_params, head_params = [], [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("in_proj"):
                input_params.append(param)
            elif name.startswith("head"):
                head_params.append(param)
            else:
                hidden_params.append(param)
        return [
            {"params": input_params, "lr": base_lr},
            {"params": hidden_params, "lr": base_lr / width_mult},
            {"params": head_params, "lr": base_lr / width_mult},
        ]


def main() -> None:
    if not HAS_TORCH:
        print("PyTorch not installed; skipping PyTorch ResidualMLP demo.")
        return

    model = ResidualMLP(d_in=32, d_model=128, d_out=10, num_layers=12)
    x = torch.randn(8, 32)
    out = model(x)
    print(f"ResidualMLP output shape: {tuple(out.shape)}, std={out.std().item():.4f}")
    groups = get_mup_param_groups(model, base_lr=1e-3, width_mult=4.0)
    print("muP LRs:", [g["lr"] for g in groups])


if __name__ == "__main__":
    main()
