"""SimCLR InfoNCE Contrastive Loss and MAE 75% Random Patch Masking."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce_loss(
    z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1
) -> torch.Tensor:
    """
    SimCLR InfoNCE loss for two augmented views z1, z2 of shape (B, D).
    """
    batch_size = z1.shape[0]
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = (z @ z.T) / temperature   # (2B, 2B)

    # Mask out self-similarity on the diagonal
    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))

    # Positive pair for index i in [0..B-1] is i + B; for i in [B..2B-1] is i - B
    labels = torch.cat(
        [
            torch.arange(batch_size, 2 * batch_size, device=z.device),
            torch.arange(0, batch_size, device=z.device),
        ],
        dim=0,
    )
    return F.cross_entropy(sim, labels)


def mae_random_masking(
    x: torch.Tensor, mask_ratio: float = 0.75
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    MAE random patch masking: keep (1 - mask_ratio) visible tokens.
    Args:
        x: (B, N, D) patch tokens
    Returns:
        x_visible: (B, N_keep, D)
        mask: (B, N) binary mask (0 = keep, 1 = masked)
        ids_restore: (B, N) indices to unshuffle tokens in decoder
    """
    b, n, d = x.shape
    len_keep = int(n * (1.0 - mask_ratio))

    noise = torch.rand(b, n, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    ids_keep = ids_shuffle[:, :len_keep]
    x_visible = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, d))

    mask = torch.ones((b, n), device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return x_visible, mask, ids_restore


if __name__ == "__main__":
    z1 = torch.randn(16, 128)
    z2 = z1 + 0.05 * torch.randn(16, 128)
    loss = info_nce_loss(z1, z2, temperature=0.1)
    print(f"SimCLR InfoNCE loss (aligned pairs): {loss.item():.4f}")

    tokens = torch.randn(2, 196, 768)
    vis, mask, ids_restore = mae_random_masking(tokens, mask_ratio=0.75)
    print(f"MAE masking: {tokens.shape} -> visible={vis.shape}, mask_mean={mask.mean().item():.2f}")
