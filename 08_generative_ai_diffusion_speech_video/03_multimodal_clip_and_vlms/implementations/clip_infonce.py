"""
From-scratch CLIP Dual Encoder + Symmetric InfoNCE Loss in PyTorch.

Demonstrates:
1. L2-normalized image and text embeddings.
2. Learnable temperature logit_scale clamped at ln(100).
3. Symmetric InfoNCE loss: 0.5 * (CE(logits, I) + CE(logits.T, I)).
4. Top-1 bidirectional retrieval evaluation on synthetic paired data.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPDualEncoder(nn.Module):
    def __init__(self, img_dim: int = 64, txt_dim: int = 48, embed_dim: int = 32) -> None:
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(txt_dim, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
        )
        # Initialize temperature tau = 0.07 -> logit_scale = ln(1 / 0.07) ~= 2.659
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(
        self, img_feats: torch.Tensor, txt_feats: torch.Tensor
    ) -> torch.Tensor:
        img_emb = F.normalize(self.img_proj(img_feats), dim=-1)
        txt_emb = F.normalize(self.txt_proj(txt_feats), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * (img_emb @ txt_emb.T)  # [B, B]


def clip_infonce_loss(logits: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE loss over a [B, B] similarity matrix."""
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_i2t + loss_t2i)


@torch.no_grad()
def top1_retrieval_accuracy(logits: torch.Tensor) -> tuple[float, float]:
    labels = torch.arange(logits.size(0), device=logits.device)
    i2t_acc = (logits.argmax(dim=1) == labels).float().mean().item()
    t2i_acc = (logits.argmax(dim=0) == labels).float().mean().item()
    return i2t_acc, t2i_acc


def main() -> None:
    torch.manual_seed(0)
    # Create 128 synthetic paired (image, text) concepts sharing a latent factor z
    n_pairs, z_dim = 128, 16
    z = torch.randn(n_pairs, z_dim)
    W_img = torch.randn(z_dim, 64) / math.sqrt(z_dim)
    W_txt = torch.randn(z_dim, 48) / math.sqrt(z_dim)

    img_data = z @ W_img + 0.1 * torch.randn(n_pairs, 64)
    txt_data = z @ W_txt + 0.1 * torch.randn(n_pairs, 48)

    model = CLIPDualEncoder(img_dim=64, txt_dim=48, embed_dim=32)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

    i2t_0, t2i_0 = top1_retrieval_accuracy(model(img_data[:32], txt_data[:32]))
    print(f"Before training (B=32) | I2T={i2t_0:.2%} | T2I={t2i_0:.2%}")

    for step in range(1, 201):
        perm = torch.randperm(n_pairs)[:32]
        logits = model(img_data[perm], txt_data[perm])
        loss = clip_infonce_loss(logits)

        opt.zero_grad()
        loss.backward()
        opt.step()

        # Clamp logit_scale <= ln(100)
        with torch.no_grad():
            model.logit_scale.clamp_(max=math.log(100.0))

        if step % 50 == 0:
            i2t, t2i = top1_retrieval_accuracy(logits)
            print(
                f"Step {step:03d} | loss={loss.item():.4f} | "
                f"scale={model.logit_scale.exp().item():.1f} | "
                f"I2T={i2t:.2%} | T2I={t2i:.2%}"
            )


if __name__ == "__main__":
    main()
