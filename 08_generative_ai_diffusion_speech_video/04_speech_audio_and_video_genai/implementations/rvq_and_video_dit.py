"""
Residual Vector Quantization (RVQ), Video DiT Spatio-Temporal Block,
and Full-Duplex Voice Agent TTFA Latency Simulation.

Demonstrates:
1. Multi-stage ResidualVQ with Straight-Through Estimator (STE).
2. 3D Video Latent Patchify + Factorized vs Full 3D Attention token scaling.
3. Streaming vs Blocking voice agent Time-To-First-Audio (TTFA) budget.
"""

import torch
import torch.nn as nn


class VectorQuantizer(nn.Module):
    """Single-stage VQ codebook with Straight-Through Estimator (STE)."""

    def __init__(self, codebook_size: int = 128, dim: int = 32) -> None:
        super().__init__()
        self.codebook = nn.Embedding(codebook_size, dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    def forward(self, z_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z_e: [B, T, D]
        flat = z_e.reshape(-1, z_e.size(-1))
        # Squared L2 distance: ||z||^2 + ||e||^2 - 2 z.e
        dists = (
            flat.pow(2).sum(dim=1, keepdim=True)
            + self.codebook.weight.pow(2).sum(dim=1)
            - 2.0 * flat @ self.codebook.weight.T
        )
        indices = dists.argmin(dim=1).view(z_e.shape[:-1])
        z_q = self.codebook(indices)

        # Commitment + codebook loss
        vq_loss = (z_q.detach() - z_e).pow(2).mean() + 0.25 * (z_q - z_e.detach()).pow(2).mean()
        # Straight-Through Estimator: copy gradients from z_q_ste directly to z_e
        z_q_ste = z_e + (z_q - z_e).detach()
        return z_q_ste, indices, vq_loss


class ResidualVQ(nn.Module):
    """Q-stage Residual Vector Quantizer (EnCodec / Mimi style)."""

    def __init__(self, num_quantizers: int = 4, codebook_size: int = 128, dim: int = 32) -> None:
        super().__init__()
        self.quantizers = nn.ModuleList(
            [VectorQuantizer(codebook_size=codebook_size, dim=dim) for _ in range(num_quantizers)]
        )

    def forward(
        self, z_e: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, list[float]]:
        residual = z_e
        z_q_sum = torch.zeros_like(z_e)
        all_indices: list[torch.Tensor] = []
        total_loss = torch.tensor(0.0, device=z_e.device)
        stage_mses: list[float] = []

        for vq in self.quantizers:
            z_q_i, idx_i, loss_i = vq(residual)
            z_q_sum = z_q_sum + z_q_i
            residual = residual - z_q_i.detach()
            all_indices.append(idx_i)
            total_loss = total_loss + loss_i
            stage_mses.append(float((z_e - z_q_sum).pow(2).mean().item()))

        return z_q_sum, all_indices, total_loss, stage_mses


class FactorizedVideoDiTBlock(nn.Module):
    """
    Minimal Video DiT block applying Spatial Attention across (H*W)
    followed by Temporal Attention across (T).
    """

    def __init__(self, dim: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.spatial_norm = nn.LayerNorm(dim)
        self.spatial_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.temporal_norm = nn.LayerNorm(dim)
        self.temporal_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor, T: int, H: int, W: int) -> torch.Tensor:
        # x: [B, T * H * W, D]
        B, _, D = x.shape
        # 1. Spatial attention: [B * T, H * W, D]
        xs = self.spatial_norm(x).view(B * T, H * W, D)
        xs, _ = self.spatial_attn(xs, xs, xs, need_weights=False)
        x = x + xs.view(B, T * H * W, D)

        # 2. Temporal attention: [B * H * W, T, D]
        xt = self.temporal_norm(x).view(B, T, H * W, D).permute(0, 2, 1, 3).reshape(B * H * W, T, D)
        xt, _ = self.temporal_attn(xt, xt, xt, need_weights=False)
        xt = xt.view(B, H * W, T, D).permute(0, 2, 1, 3).reshape(B, T * H * W, D)
        return x + xt


def simulate_voice_ttfa() -> None:
    """Compare blocking vs streaming full-duplex voice agent TTFA."""
    t_vad = 40
    t_asr_blocking, t_asr_streaming = 350, 100
    t_llm_full, t_llm_first_clause = 1400, 180
    t_tts_full, t_tts_first_chunk = 900, 120

    ttfa_blocking = t_vad + t_asr_blocking + t_llm_full + t_tts_full
    ttfa_streaming = t_vad + t_asr_streaming + t_llm_first_clause + t_tts_first_chunk
    print(f"Blocking Voice TTFA  : {ttfa_blocking} ms (unusable in conversation)")
    print(f"Streaming Voice TTFA : {ttfa_streaming} ms (< 500 ms target!)")


def main() -> None:
    torch.manual_seed(0)
    # 1. RVQ demo
    z_e = torch.randn(2, 75, 32) * 0.25
    rvq = ResidualVQ(num_quantizers=4, codebook_size=128, dim=32)
    z_q, indices, vq_loss, stage_mses = rvq(z_e)
    print(f"RVQ input {tuple(z_e.shape)} -> output {tuple(z_q.shape)}, codebooks={len(indices)}")
    print("RVQ reconstruction MSE per stage:", [round(m, 5) for m in stage_mses])

    # 2. Video DiT block demo
    B, T, H, W, D = 1, 8, 12, 12, 64
    tokens = torch.randn(B, T * H * W, D)
    block = FactorizedVideoDiTBlock(dim=D, num_heads=4)
    out = block(tokens, T=T, H=H, W=W)
    print(f"Video DiT block output: {tuple(out.shape)} (full 3D attn pairs={(T*H*W)**2:,}, factorized={T*(H*W)**2 + H*W*(T**2):,})")

    # 3. Voice TTFA simulation
    simulate_voice_ttfa()


if __name__ == "__main__":
    main()
