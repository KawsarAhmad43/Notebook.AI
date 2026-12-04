"""
AnyRes Dynamic High-Resolution Tiler + PixelShuffle VLM Projector in PyTorch.

Demonstrates:
1. Aspect-ratio-preserving grid selection for high-res images/documents.
2. Slicing into local tiles + 1 global thumbnail -> [N_tiles + 1, C, tile, tile].
3. 2x2 PixelShuffle spatial token compression (4x fewer visual tokens for the LLM).
4. Prefix concatenation [visual_tokens, text_tokens] into a causal Transformer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def select_best_grid(
    img_h: int, img_w: int, tile_size: int = 336, max_tiles: int = 6
) -> tuple[int, int]:
    """
    Pick (grid_h, grid_w) with grid_h * grid_w <= max_tiles that best matches
    the image's aspect ratio and maximizes effective resolution.
    """
    target_ar = img_w / img_h
    best_grid = (1, 1)
    best_score = float("-inf")

    for gh in range(1, max_tiles + 1):
        for gw in range(1, max_tiles + 1):
            if gh * gw > max_tiles:
                continue
            grid_ar = gw / gh
            # Penalize aspect ratio mismatch, reward more tiles for high-res detail
            ar_diff = abs(math_log_ratio(target_ar, grid_ar))
            eff_w = min(img_w, gw * tile_size)
            eff_h = min(img_h, gh * tile_size)
            coverage = (eff_w * eff_h) / (gh * gw * tile_size * tile_size)
            score = -ar_diff + 0.1 * coverage + 0.01 * (gh * gw)
            if score > best_score:
                best_score = score
                best_grid = (gh, gw)
    return best_grid


def math_log_ratio(a: float, b: float) -> float:
    return float(torch.log(torch.tensor(a / b)).item())


def tile_image_anyres(
    image: torch.Tensor, tile_size: int = 336, max_tiles: int = 6
) -> tuple[torch.Tensor, tuple[int, int]]:
    """
    Split a single [C, H, W] image into (gh * gw) local tiles + 1 global thumbnail.
    Returns (tiles [gh*gw + 1, C, tile_size, tile_size], (gh, gw)).
    """
    c, h, w = image.shape
    gh, gw = select_best_grid(h, w, tile_size=tile_size, max_tiles=max_tiles)

    # 1. Global thumbnail
    thumb = F.interpolate(
        image.unsqueeze(0),
        size=(tile_size, tile_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)

    # 2. Resize to exact grid dimensions and slice into [gh*gw, C, tile_size, tile_size]
    resized = F.interpolate(
        image.unsqueeze(0),
        size=(gh * tile_size, gw * tile_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)

    # Reshape [C, gh, tile_size, gw, tile_size] -> [gh * gw, C, tile_size, tile_size]
    tiles = (
        resized.view(c, gh, tile_size, gw, tile_size)
        .permute(1, 3, 0, 2, 4)
        .reshape(gh * gw, c, tile_size, tile_size)
    )
    all_tiles = torch.cat([thumb.unsqueeze(0), tiles], dim=0)
    return all_tiles, (gh, gw)


class PixelShuffleProjector(nn.Module):
    """
    Compresses a 2D grid of ViT patch tokens by 2x2 (4x fewer tokens)
    and projects them into the LLM hidden dimension.
    """

    def __init__(self, vis_dim: int = 256, llm_dim: int = 512) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(vis_dim * 4, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, patch_tokens: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        # patch_tokens: [N_tiles, H_p * W_p, vis_dim]
        n, _, d = patch_tokens.shape
        hp, wp = grid_hw
        assert hp % 2 == 0 and wp % 2 == 0, "Patch grid must be divisible by 2"

        x = patch_tokens.view(n, hp, wp, d)
        # Group 2x2 patches into channels: [N, hp/2, 2, wp/2, 2, d] -> [N, hp/2, wp/2, 4*d]
        x = x.view(n, hp // 2, 2, wp // 2, 2, d).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(n, (hp // 2) * (wp // 2), 4 * d)
        return self.mlp(x)


class ToyVLM(nn.Module):
    """Minimal ViT-Patchify -> PixelShuffleProjector -> Causal LLM prototype."""

    def __init__(self, tile_size: int = 56, patch_size: int = 14, vis_dim: int = 128, llm_dim: int = 256) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.grid_hw = (tile_size // patch_size, tile_size // patch_size)
        self.patch_embed = nn.Conv2d(3, vis_dim, kernel_size=patch_size, stride=patch_size)
        self.projector = PixelShuffleProjector(vis_dim=vis_dim, llm_dim=llm_dim)
        self.text_embed = nn.Embedding(1000, llm_dim)
        layer = nn.TransformerEncoderLayer(d_model=llm_dim, nhead=4, batch_first=True)
        self.llm = nn.TransformerEncoder(layer, num_layers=1)

    def forward(self, tiles: torch.Tensor, text_ids: torch.Tensor) -> torch.Tensor:
        # tiles: [N_tiles, 3, tile_size, tile_size]
        vis = self.patch_embed(tiles)  # [N_tiles, vis_dim, hp, wp]
        vis = vis.flatten(2).transpose(1, 2)  # [N_tiles, hp*wp, vis_dim]
        vis_proj = self.projector(vis, self.grid_hw)  # [N_tiles, (hp*wp)//4, llm_dim]
        vis_stream = vis_proj.reshape(1, -1, vis_proj.size(-1))  # [1, N_vis_total, llm_dim]

        txt_stream = self.text_embed(text_ids)  # [1, L_txt, llm_dim]
        fused = torch.cat([vis_stream, txt_stream], dim=1)

        seq_len = fused.size(1)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        return self.llm(fused, mask=causal_mask)


def main() -> None:
    torch.manual_seed(0)
    # Simulate a wide 2:1 document screenshot (224 x 448) with tile_size=56
    doc_img = torch.randn(3, 224, 448)
    tiles, grid = tile_image_anyres(doc_img, tile_size=56, max_tiles=6)
    print(f"Input doc shape: {tuple(doc_img.shape)} -> AnyRes grid={grid}, tiles={tuple(tiles.shape)}")

    vlm = ToyVLM(tile_size=56, patch_size=14, vis_dim=128, llm_dim=256)
    text_ids = torch.randint(0, 1000, (1, 12))
    out = vlm(tiles, text_ids)
    print(f"VLM fused output shape: {tuple(out.shape)} (visual_tokens={tiles.size(0) * 4}, text_tokens=12)")


if __name__ == "__main__":
    main()
