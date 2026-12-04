"""
Exercises 05.4.1 & 05.4.2: Differential LR Optimizer, Knowledge Distillation & InfoNCE.

Complete the TODOs below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_differential_optimizer(
    backbone: nn.Module,
    head: nn.Module,
    backbone_lr: float = 1e-4,
    head_lr: float = 1e-3,
) -> torch.optim.AdamW:
    """
    TODO 1 (Ex 05.4.1): Return an AdamW optimizer with 2 parameter groups:
      - Group 0: backbone.parameters() with lr = backbone_lr
      - Group 1: head.parameters() with lr = head_lr
    """
    raise NotImplementedError("Implement build_differential_optimizer")


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> torch.Tensor:
    """
    TODO 2 (Ex 05.4.2): Implement Knowledge Distillation loss:
      L_KD = (1 - alpha) * CE(targets, student_logits)
             + alpha * (T^2) * KL(p_teacher^T || p_student^T)

    Hints:
      1. ce = F.cross_entropy(student_logits, targets)
      2. p_teacher = F.softmax(teacher_logits / temperature, dim=-1)
      3. log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
      4. kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (temperature ** 2)
    """
    raise NotImplementedError("Implement distillation_loss")


def info_nce_loss(
    z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1
) -> torch.Tensor:
    """
    TODO 3 (SSL Bonus): Implement SimCLR InfoNCE loss for (B, D) views z1, z2.

    Hints:
      1. L2-normalize z1 and z2 along dim=-1.
      2. Concatenate z = torch.cat([z1, z2], dim=0) -> (2B, D).
      3. Compute sim = (z @ z.T) / temperature.
      4. Fill diagonal with -inf using torch.eye(2*B, dtype=torch.bool).
      5. Positive targets: [B..2B-1, 0..B-1]. Return F.cross_entropy(sim, labels).
    """
    raise NotImplementedError("Implement info_nce_loss")
