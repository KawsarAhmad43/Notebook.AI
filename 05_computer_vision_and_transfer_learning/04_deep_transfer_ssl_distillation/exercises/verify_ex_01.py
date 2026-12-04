"""Verification script for Exercises 05.4.1 & 05.4.2."""

from __future__ import annotations

import torch
import torch.nn as nn

from ex_01_transfer_and_kd import (
    build_differential_optimizer,
    distillation_loss,
    info_nce_loss,
)


def run_tests() -> None:
    # 1. Differential LR check
    backbone = nn.Linear(16, 16)
    head = nn.Linear(16, 4)
    opt = build_differential_optimizer(backbone, head, backbone_lr=1e-4, head_lr=1e-3)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == 1e-4
    assert opt.param_groups[1]["lr"] == 1e-3

    # 2. Knowledge Distillation T^2 scaling check
    s_logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 1.5, 0.2]], requires_grad=True)
    t_logits = torch.tensor([[3.0, 0.2, -1.0], [0.0, 2.0, 0.1]])
    targets = torch.tensor([0, 1])

    loss_t1 = distillation_loss(s_logits, t_logits, targets, temperature=1.0, alpha=1.0)
    loss_t1.backward()
    grad_t1 = s_logits.grad.norm().item()

    s_logits.grad.zero_()
    loss_t4 = distillation_loss(s_logits, t_logits, targets, temperature=4.0, alpha=1.0)
    loss_t4.backward()
    grad_t4 = s_logits.grad.norm().item()

    # With T^2 scaling, grad_t4 remains O(1) relative to grad_t1 (not collapsed by 1/16)
    assert grad_t4 > 0.25 * grad_t1, (
        f"Gradient collapsed at T=4 ({grad_t4:.4f} vs {grad_t1:.4f}); did you multiply KL by T^2?"
    )

    # 3. InfoNCE check: aligned pairs must have much lower loss than random pairs
    torch.manual_seed(0)
    z1 = torch.randn(16, 64)
    loss_aligned = info_nce_loss(z1, z1.clone(), temperature=0.1)
    loss_random = info_nce_loss(z1, torch.randn(16, 64), temperature=0.1)
    assert loss_aligned < loss_random, "Aligned InfoNCE loss should be lower than random pairs"

    print("ALL TESTS PASSED for Ex 05.4.1 & 05.4.2 (Transfer, KD & InfoNCE)!")


if __name__ == "__main__":
    run_tests()
