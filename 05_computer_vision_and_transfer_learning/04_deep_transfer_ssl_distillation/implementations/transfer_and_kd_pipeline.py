"""Differential LR Transfer Learning and Teacher-Student Knowledge Distillation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyBackboneWithHead(nn.Module):
    """Simple split between pretrained `backbone` and task `head`."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def build_differential_optimizer(
    model: TinyBackboneWithHead,
    backbone_lr: float = 1e-4,
    head_lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    """Assign lower LR to pretrained backbone and higher LR to the new head."""
    param_groups = [
        {"params": model.backbone.parameters(), "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": model.head.parameters(), "lr": head_lr, "weight_decay": weight_decay},
    ]
    return torch.optim.AdamW(param_groups)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> torch.Tensor:
    """
    L_KD = (1 - alpha) * CE(y, p_s) + alpha * (T^2) * KL(p_t^T || p_s^T)
    """
    ce_loss = F.cross_entropy(student_logits, targets)
    p_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
    kl_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (temperature ** 2)
    return (1.0 - alpha) * ce_loss + alpha * kl_loss


def run_kd_demo() -> None:
    torch.manual_seed(42)
    teacher = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 10),
    ).eval()

    student = TinyBackboneWithHead(num_classes=10)
    opt = build_differential_optimizer(student, backbone_lr=5e-4, head_lr=2e-3)

    x = torch.randn(32, 3, 16, 16)
    y = torch.randint(0, 10, (32,))

    with torch.no_grad():
        t_logits = teacher(x)

    for step in range(5):
        opt.zero_grad()
        s_logits = student(x)
        loss = distillation_loss(s_logits, t_logits, y, temperature=4.0, alpha=0.7)
        loss.backward()
        opt.step()
        if step in (0, 4):
            print(f"KD Step {step} | loss={loss.item():.4f}")


if __name__ == "__main__":
    run_kd_demo()
