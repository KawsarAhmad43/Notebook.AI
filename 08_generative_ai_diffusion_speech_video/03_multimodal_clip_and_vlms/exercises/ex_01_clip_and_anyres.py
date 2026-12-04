"""
Exercise 08.3.1: Symmetric CLIP InfoNCE Loss & AnyRes Tiling

Complete the 3 TODOs below, then run:
    python 08_generative_ai_diffusion_speech_video/03_multimodal_clip_and_vlms/exercises/verify_ex_01.py
"""

import torch
import torch.nn.functional as F


def clip_infonce_loss(
    img_emb: torch.Tensor, txt_emb: torch.Tensor, logit_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    TODO 1: Compute L2-normalized cosine similarity logits and symmetric InfoNCE loss.
    Return (loss, logits) where logits has shape [B, B].
    Hint:
      1. img_norm = F.normalize(img_emb, dim=-1)
      2. txt_norm = F.normalize(txt_emb, dim=-1)
      3. scale = logit_scale.exp().clamp(max=100.0)
      4. logits = scale * (img_norm @ txt_norm.T)
      5. labels = torch.arange(logits.size(0), device=logits.device)
      6. loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    """
    raise NotImplementedError("TODO 1: implement clip_infonce_loss")


def tile_image_with_thumbnail(
    image: torch.Tensor, grid_h: int, grid_w: int, tile_size: int
) -> torch.Tensor:
    """
    TODO 2: Given image [C, H, W], return [grid_h * grid_w + 1, C, tile_size, tile_size]
    where index 0 is the global thumbnail and indices 1..grid_h*grid_w are the
    cropped grid tiles.
    Hint:
      - Use F.interpolate(image.unsqueeze(0), size=..., mode="bilinear", align_corners=False).squeeze(0)
      - Reshape resized [C, grid_h * tile_size, grid_w * tile_size] into
        [C, grid_h, tile_size, grid_w, tile_size], permute to [grid_h, grid_w, C, tile_size, tile_size],
        and reshape to [grid_h * grid_w, C, tile_size, tile_size].
      - Concatenate [thumb.unsqueeze(0), tiles] along dim=0.
    """
    raise NotImplementedError("TODO 2: implement tile_image_with_thumbnail")


def pixel_shuffle_2x2(patch_tokens: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
    """
    TODO 3: Compress [N, hp * wp, D] into [N, (hp // 2) * (wp // 2), 4 * D]
    by grouping 2x2 neighboring spatial patches into the channel dimension.
    """
    raise NotImplementedError("TODO 3: implement pixel_shuffle_2x2")
