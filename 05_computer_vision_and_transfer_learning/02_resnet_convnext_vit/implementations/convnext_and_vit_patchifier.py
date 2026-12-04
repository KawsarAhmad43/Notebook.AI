"""ConvNeXt Block and Vision Transformer (ViT) Patchifier in PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvNeXtBlock(nn.Module):
    """
    ConvNeXt block:
      7x7 Depthwise Conv -> Permute to NHWC -> LayerNorm ->
      1x1 Linear (4x expand) -> GELU -> 1x1 Linear -> LayerScale -> Permute to NCHW + Residual
    """

    def __init__(self, dim: int, layer_scale_init: float = 1e-6) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init * torch.ones(dim))
            if layer_scale_init > 0
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (B, C, H, W) -> (B, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (B, H, W, C) -> (B, C, H, W)
        return shortcut + x


class ViTPatchEmbed(nn.Module):
    """
    Turns (B, C, H, W) images into (B, N + 1, D) patch tokens + [CLS] + 2D pos embeds.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches + 1, embed_dim) * 0.02
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        # (B, 3, 224, 224) -> (B, 768, 14, 14) -> (B, 768, 196) -> (B, 196, 768)
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)  # (B, 197, 768)
        return tokens + self.pos_embed


def demo() -> None:
    x_feat = torch.randn(2, 96, 56, 56)
    cnx = ConvNeXtBlock(dim=96)
    y_feat = cnx(x_feat)
    print(f"ConvNeXtBlock: {x_feat.shape} -> {y_feat.shape}")

    img = torch.randn(2, 3, 224, 224)
    patcher = ViTPatchEmbed(img_size=224, patch_size=16, embed_dim=768)
    tokens = patcher(img)
    print(f"ViTPatchEmbed: {img.shape} -> {tokens.shape}")


if __name__ == "__main__":
    demo()
