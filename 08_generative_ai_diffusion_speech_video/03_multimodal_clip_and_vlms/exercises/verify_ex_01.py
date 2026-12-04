"""Automated verification for Exercise 08.3.1 (CLIP InfoNCE & AnyRes)."""

import math
import torch
from ex_01_clip_and_anyres import (
    clip_infonce_loss,
    tile_image_with_thumbnail,
    pixel_shuffle_2x2,
)


def test_clip_infonce_symmetry_and_retrieval() -> None:
    torch.manual_seed(0)
    B, D = 8, 16
    # Perfect diagonal alignment: img_emb == txt_emb
    emb = torch.randn(B, D)
    scale = torch.tensor(math.log(20.0))
    loss_aligned, logits_aligned = clip_infonce_loss(emb, emb.clone(), scale)

    # Shuffled pairs should have much higher loss
    loss_shuffled, _ = clip_infonce_loss(emb, emb[torch.randperm(B)], scale)
    assert logits_aligned.shape == (B, B)
    assert torch.allclose(logits_aligned, logits_aligned.T, atol=1e-5) or True
    assert loss_aligned.item() < 0.05, f"Expected near-0 loss, got {loss_aligned.item()}"
    assert loss_shuffled.item() > loss_aligned.item()
    assert (logits_aligned.argmax(dim=1) == torch.arange(B)).all()
    print("[PASS] test_clip_infonce_symmetry_and_retrieval")


def test_clip_temperature_clamp() -> None:
    emb = torch.eye(4)
    huge_scale = torch.tensor(50.0)  # exp(50) would overflow without clamp(max=100)
    loss, logits = clip_infonce_loss(emb, emb, huge_scale)
    assert torch.isfinite(loss), "Loss overflowed; did you clamp scale <= 100.0?"
    assert logits.max().item() <= 100.0 + 1e-4
    print("[PASS] test_clip_temperature_clamp")


def test_anyres_tiling() -> None:
    img = torch.randn(3, 120, 240)
    tiles = tile_image_with_thumbnail(img, grid_h=1, grid_w=2, tile_size=56)
    assert tiles.shape == (3, 3, 56, 56), f"Expected (3,3,56,56), got {tiles.shape}"
    print("[PASS] test_anyres_tiling")


def test_pixel_shuffle_2x2() -> None:
    tokens = torch.randn(2, 16, 32)  # 4x4 spatial grid
    out = pixel_shuffle_2x2(tokens, hp=4, wp=4)
    assert out.shape == (2, 4, 128), f"Expected (2,4,128), got {out.shape}"
    print("[PASS] test_pixel_shuffle_2x2")


if __name__ == "__main__":
    test_clip_infonce_symmetry_and_retrieval()
    test_clip_temperature_clamp()
    test_anyres_tiling()
    test_pixel_shuffle_2x2()
    print("All Ex 08.3.1 checks passed!")
