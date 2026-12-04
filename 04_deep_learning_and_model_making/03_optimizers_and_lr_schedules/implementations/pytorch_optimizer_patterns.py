"""
Production PyTorch optimizer pattern:
1. Split parameters into decayed (2D+ weights) and non-decayed (1D biases, norms).
2. Configure torch.optim.AdamW + LambdaLR cosine warmup + global grad clipping.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:

    def build_adamw_with_decay_split(
        model: nn.Module, lr: float = 3e-4, weight_decay: float = 0.1
    ) -> torch.optim.AdamW:
        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # Never decay 1D tensors (biases, LayerNorm/RMSNorm weights)
            if param.ndim >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

        optim_groups: List[Dict[str, Any]] = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

    def build_cosine_scheduler(
        optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1
    ) -> torch.optim.lr_scheduler.LambdaLR:
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, progress)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main() -> None:
    if not HAS_TORCH:
        print("PyTorch not installed; skipping PyTorch optimizer pattern demo.")
        return

    model = nn.Sequential(nn.Linear(16, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 4))
    opt = build_adamw_with_decay_split(model, lr=1e-3, weight_decay=0.1)
    sched = build_cosine_scheduler(opt, warmup_steps=5, total_steps=50)
    print(f"Decay group tensors: {len(opt.param_groups[0]['params'])}, No-decay: {len(opt.param_groups[1]['params'])}")

    x = torch.randn(8, 16)
    target = torch.randn(8, 4)
    for step in range(10):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x), target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        sched.step()
    print(f"Final loss after 10 steps: {loss.item():.4f}")


if __name__ == "__main__":
    main()
