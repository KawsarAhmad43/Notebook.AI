"""
Convolutional Variational Autoencoder (Conv-VAE) from scratch in PyTorch.

Demonstrates:
1. Reparameterization trick: z = mu + exp(0.5 * logvar) * eps
2. ELBO loss = Reconstruction (BCE/MSE) + beta * KL(q(z|x) || N(0, I))
3. Smooth 2D latent manifold interpolation on synthetic 28x28 shapes (offline-ready).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def make_synthetic_shapes(num_samples: int = 512, seed: int = 42) -> torch.Tensor:
    """Create a synthetic 28x28 grayscale dataset of circles, crosses, and bars."""
    g = torch.Generator().manual_seed(seed)
    images = torch.zeros(num_samples, 1, 28, 28)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 28),
        torch.linspace(-1.0, 1.0, 28),
        indexing="ij",
    )
    for i in range(num_samples):
        mode = i % 3
        cx = float(torch.empty(1).uniform_(-0.25, 0.25, generator=g))
        cy = float(torch.empty(1).uniform_(-0.25, 0.25, generator=g))
        if mode == 0:
            # Filled circle
            r = float(torch.empty(1).uniform_(0.30, 0.55, generator=g))
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
        elif mode == 1:
            # Cross
            mask = (torch.abs(xx - cx) < 0.14) | (torch.abs(yy - cy) < 0.14)
        else:
            # Diagonal bar
            mask = torch.abs((xx - cx) - (yy - cy)) < 0.18
        images[i, 0] = mask.float()
    return images


class ConvVAE(nn.Module):
    """28x28 Convolutional VAE with a configurable latent dimension."""

    def __init__(self, latent_dim: int = 2) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: [B, 1, 28, 28] -> [B, 32, 14, 14] -> [B, 64, 7, 7]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

        # Decoder: [B, latent_dim] -> [B, 64, 7, 7] -> [B, 1, 28, 28]
        self.fc_dec = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            # Outputs logits; apply sigmoid at inference or use binary_cross_entropy_with_logits
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z = mu + std * eps so gradients flow through mu and logvar."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc_dec(z)).view(-1, 64, 7, 7)
        return self.decoder(h)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode_logits(z)
        return logits, mu, logvar


def vae_elbo_loss(
    x: torch.Tensor,
    logits: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute negative ELBO = Reconstruction + beta * KL.
    Both terms are summed per sample and averaged over the batch so their scales match.
    """
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
    recon = recon.flatten(1).sum(dim=1).mean()

    # Analytical KL(N(mu, sigma^2) || N(0, I))
    kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    kl = kl.mean()

    total = recon + beta * kl
    return total, recon, kl


@torch.no_grad()
def sample_latent_grid(
    model: ConvVAE, grid_size: int = 5, span: float = 2.0, device: str = "cpu"
) -> torch.Tensor:
    """Decode a 2D grid of latent points in [-span, span]^2."""
    assert model.latent_dim == 2, "2D grid requires latent_dim == 2"
    model.eval()
    coords = torch.linspace(-span, span, grid_size, device=device)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    z_grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [G*G, 2]
    probs = torch.sigmoid(model.decode_logits(z_grid))
    return probs.view(grid_size, grid_size, 28, 28)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    data = make_synthetic_shapes(num_samples=512)
    loader = DataLoader(TensorDataset(data), batch_size=64, shuffle=True)

    model = ConvVAE(latent_dim=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    for epoch in range(1, 11):
        # Linear KL warmup over first 5 epochs to prevent posterior collapse
        beta = min(1.0, epoch / 5.0)
        total_sum, recon_sum, kl_sum = 0.0, 0.0, 0.0
        for (x,) in loader:
            x = x.to(device)
            logits, mu, logvar = model(x)
            loss, recon, kl = vae_elbo_loss(x, logits, mu, logvar, beta=beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_sum += loss.item()
            recon_sum += recon.item()
            kl_sum += kl.item()

        n = len(loader)
        print(
            f"Epoch {epoch:02d} | beta={beta:.2f} | "
            f"loss={total_sum/n:.2f} (recon={recon_sum/n:.2f}, kl={kl_sum/n:.2f})"
        )

    grid = sample_latent_grid(model, grid_size=5, span=2.0, device=device)
    print(f"Generated 2D latent manifold grid shape: {tuple(grid.shape)}")


if __name__ == "__main__":
    main()
