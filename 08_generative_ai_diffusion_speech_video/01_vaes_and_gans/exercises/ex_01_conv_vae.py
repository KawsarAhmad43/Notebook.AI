"""
Exercise 08.1.1: Convolutional VAE & Reparameterization Trick

Complete the 4 TODOs below, then run:
    python 08_generative_ai_diffusion_speech_video/01_vaes_and_gans/exercises/verify_ex_01.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExerciseConvVAE(nn.Module):
    """28x28 Convolutional VAE for Ex 08.1.1."""

    def __init__(self, latent_dim: int = 2) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        TODO 1: Implement the reparameterization trick.
        Hint:
          1. Compute std = torch.exp(0.5 * logvar)
          2. Sample eps = torch.randn_like(std)
          3. Return mu + std * eps
        """
        raise NotImplementedError("TODO 1: implement reparameterize")

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc_dec(z)).view(-1, 64, 7, 7)
        return self.decoder(h)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        TODO 2: Wire encode -> reparameterize -> decode_logits.
        Return (logits, mu, logvar).
        """
        raise NotImplementedError("TODO 2: implement forward")


def compute_vae_elbo(
    x: torch.Tensor,
    logits: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    TODO 3: Compute (total_loss, recon_loss, kl_loss).
    Hint:
      - recon_loss: F.binary_cross_entropy_with_logits(logits, x, reduction="none")
        summed over (C, H, W) and averaged over batch B.
      - kl_loss: -0.5 * sum(1 + logvar - mu^2 - exp(logvar), dim=1), averaged over batch B.
      - total_loss = recon_loss + beta * kl_loss
    """
    raise NotImplementedError("TODO 3: implement compute_vae_elbo")


@torch.no_grad()
def generate_manifold_grid(
    model: ExerciseConvVAE, grid_size: int = 5, span: float = 2.0
) -> torch.Tensor:
    """
    TODO 4: Decode a 2D grid of points in [-span, span]^2.
    Return probabilities (after sigmoid) of shape [grid_size, grid_size, 28, 28].
    Hint:
      - Use torch.linspace(-span, span, grid_size) and torch.meshgrid(..., indexing="ij").
      - Flatten to [grid_size * grid_size, 2], call model.decode_logits, apply torch.sigmoid,
        and reshape to [grid_size, grid_size, 28, 28].
    """
    raise NotImplementedError("TODO 4: implement generate_manifold_grid")
