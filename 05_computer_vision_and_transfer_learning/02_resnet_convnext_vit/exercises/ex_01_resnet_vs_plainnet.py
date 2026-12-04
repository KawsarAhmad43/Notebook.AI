"""
Exercise 05.2.1: Pre-Activation ResNet vs PlainNet + ViT Patchifier.

Complete the TODOs below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreActResBlock(nn.Module):
    """
    TODO 1: Implement a Pre-Activation Residual Block:
      BN(in_c) -> ReLU -> Conv3x3(in_c -> out_c, stride) ->
      BN(out_c) -> ReLU -> Conv3x3(out_c -> out_c, stride=1) + shortcut(x)

    Hint:
      If stride != 1 or in_c != out_c, shortcut must be a 1x1 Conv2d(in_c, out_c, 1, stride=stride, bias=False).
      Otherwise shortcut is nn.Identity().
    """

    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        raise NotImplementedError("Initialize PreActResBlock layers")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement PreActResBlock forward")


class ViTPatchEmbed(nn.Module):
    """
    TODO 2: Convert (B, in_chans, img_size, img_size) into (B, N + 1, embed_dim)
    where N = (img_size // patch_size) ** 2, with a prepended [CLS] token and
    learnable positional embeddings.

    Hints:
      1. Use nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size).
      2. Flatten spatial dims (dim=2) and transpose(1, 2) -> (B, N, embed_dim).
      3. Expand self.cls_token to (B, 1, embed_dim) and torch.cat along dim=1.
      4. Add self.pos_embed of shape (1, N + 1, embed_dim).
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        raise NotImplementedError("Initialize ViTPatchEmbed layers")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implement ViTPatchEmbed forward")
