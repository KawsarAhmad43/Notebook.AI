"""Automated verification for Exercise 08.1.1 (Conv-VAE)."""

import math
import torch
from ex_01_conv_vae import ExerciseConvVAE, compute_vae_elbo, generate_manifold_grid


def test_reparameterize_gradients() -> None:
    mu = torch.tensor([[1.0, -0.5]], requires_grad=True)
    logvar = torch.tensor([[0.2, -0.4]], requires_grad=True)
    z = ExerciseConvVAE.reparameterize(mu, logvar)
    assert z.shape == (1, 2), f"Expected (1, 2), got {z.shape}"
    z.sum().backward()
    assert mu.grad is not None and torch.allclose(mu.grad, torch.ones_like(mu)), (
        "mu.grad must be 1.0; did you use reparameterization?"
    )
    assert logvar.grad is not None, "logvar.grad must not be None!"
    print("[PASS] test_reparameterize_gradients")


def test_forward_shapes() -> None:
    model = ExerciseConvVAE(latent_dim=2)
    x = torch.rand(4, 1, 28, 28)
    logits, mu, logvar = model(x)
    assert logits.shape == (4, 1, 28, 28), f"Bad logits shape: {logits.shape}"
    assert mu.shape == (4, 2), f"Bad mu shape: {mu.shape}"
    assert logvar.shape == (4, 2), f"Bad logvar shape: {logvar.shape}"
    print("[PASS] test_forward_shapes")


def test_elbo_kl_exactness() -> None:
    x = torch.full((2, 1, 28, 28), 0.5)
    logits = torch.zeros_like(x)

    # Case 1: N(0, I) -> KL must be 0.0
    mu0 = torch.zeros(2, 2)
    lv0 = torch.zeros(2, 2)
    total0, recon0, kl0 = compute_vae_elbo(x, logits, mu0, lv0, beta=1.0)
    assert abs(kl0.item()) < 1e-6, f"Expected KL=0 for N(0,I), got {kl0.item()}"
    expected_recon = 28 * 28 * math.log(2.0)
    assert abs(recon0.item() - expected_recon) < 1e-3, (
        f"Expected recon~{expected_recon:.2f}, got {recon0.item():.2f}"
    )

    # Case 2: mu=[1, 0], logvar=[0, 0] -> KL = 0.5 * 1^2 = 0.5
    mu1 = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    _, _, kl1 = compute_vae_elbo(x, logits, mu1, lv0, beta=2.0)
    assert abs(kl1.item() - 0.5) < 1e-5, f"Expected KL=0.5, got {kl1.item()}"
    print("[PASS] test_elbo_kl_exactness")


def test_manifold_grid() -> None:
    model = ExerciseConvVAE(latent_dim=2)
    grid = generate_manifold_grid(model, grid_size=4, span=1.5)
    assert grid.shape == (4, 4, 28, 28), f"Expected (4,4,28,28), got {grid.shape}"
    assert (grid >= 0.0).all() and (grid <= 1.0).all(), "Grid must be probabilities in [0,1]"
    print("[PASS] test_manifold_grid")


if __name__ == "__main__":
    test_reparameterize_gradients()
    test_forward_shapes()
    test_elbo_kl_exactness()
    test_manifold_grid()
    print("All Ex 08.1.1 checks passed!")
