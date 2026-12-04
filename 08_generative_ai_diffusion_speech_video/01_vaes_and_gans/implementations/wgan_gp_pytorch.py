"""
WGAN-GP (Wasserstein GAN with Gradient Penalty) in PyTorch.

Key invariants demonstrated:
1. Critic uses GroupNorm/LayerNorm instead of BatchNorm (BatchNorm couples batch
   samples and breaks the per-sample 1-Lipschitz gradient penalty).
2. Gradient penalty uses create_graph=True so second-order gradients flow into
   Critic parameters during backward().
3. Critic updates n_critic=5 times per Generator update.
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """Maps latent z ~ N(0, I) of shape [B, z_dim] to [B, 1, 28, 28] in [-1, 1]."""

    def __init__(self, z_dim: int = 64) -> None:
        super().__init__()
        self.fc = nn.Linear(z_dim, 128 * 7 * 7)
        self.net = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 128, 7, 7)
        return self.net(h)


class Critic(nn.Module):
    """
    WGAN-GP Critic. Outputs an unbounded real scalar [B, 1].
    Uses GroupNorm (1 group = LayerNorm over C,H,W) instead of BatchNorm.
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(num_groups=1, num_channels=128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_gradient_penalty(
    critic: Critic, real: torch.Tensor, fake: torch.Tensor
) -> torch.Tensor:
    """
    Enforce ||grad_{x_hat} D(x_hat)||_2 -> 1 along straight-line interpolations
    between real and fake samples.
    """
    batch_size = real.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=real.device)
    interpolates = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)

    scores = critic(interpolates)
    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interpolates,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,   # Critical: allow backprop through the gradient norm!
        retain_graph=True,
    )[0]

    grads = grads.view(batch_size, -1)
    grad_norm = grads.norm(2, dim=1)
    return ((grad_norm - 1.0) ** 2).mean()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    z_dim = 64
    lambda_gp = 10.0
    n_critic = 5
    batch_size = 32

    gen = Generator(z_dim=z_dim).to(device)
    critic = Critic().to(device)

    # Standard WGAN-GP Adam betas: (0.0, 0.9)
    opt_g = torch.optim.Adam(gen.parameters(), lr=1e-4, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=1e-4, betas=(0.0, 0.9))

    # Synthetic real data in [-1, 1]
    real_data = torch.sin(torch.linspace(-3, 3, 28 * 28)).view(1, 1, 28, 28)
    real_batch = real_data.repeat(batch_size, 1, 1, 1).to(device)
    real_batch = (real_batch + 0.05 * torch.randn_like(real_batch)).clamp(-1.0, 1.0)

    for step in range(1, 6):
        c_loss_val, gp_val = 0.0, 0.0
        for _ in range(n_critic):
            z = torch.randn(batch_size, z_dim, device=device)
            fake_batch = gen(z).detach()

            c_real = critic(real_batch).mean()
            c_fake = critic(fake_batch).mean()
            gp = compute_gradient_penalty(critic, real_batch, fake_batch)

            c_loss = (c_fake - c_real) + lambda_gp * gp
            opt_c.zero_grad()
            c_loss.backward()
            opt_c.step()

            c_loss_val = c_loss.item()
            gp_val = gp.item()

        # Generator step
        z = torch.randn(batch_size, z_dim, device=device)
        fake_batch = gen(z)
        g_loss = -critic(fake_batch).mean()
        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()

        print(
            f"Step {step:02d} | C_loss={c_loss_val:.4f} | "
            f"GP={gp_val:.4f} | G_loss={g_loss.item():.4f}"
        )


if __name__ == "__main__":
    main()
