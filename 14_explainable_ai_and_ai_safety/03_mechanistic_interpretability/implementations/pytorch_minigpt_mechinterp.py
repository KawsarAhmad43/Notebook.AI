"""Production PyTorch Mechanistic Interpretability: SAE + Logit Lens + Activation Patching.

Requires: torch
Run:
    python pytorch_minigpt_mechinterp.py
"""

from __future__ import annotations

import sys


def main() -> None:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        print(
            f"PyTorch not installed ({exc}).\n"
            "Install with: pip install torch\n"
            "For zero-dependency execution, run pure_python_sae_and_logit_lens.py instead."
        )
        sys.exit(0)

    class SparseAutoencoder(nn.Module):
        """Standard Anthropic-style ReLU Sparse Autoencoder with unit-norm decoder."""

        def __init__(self, d_model: int, d_dict: int, l1_coef: float = 1e-2) -> None:
            super().__init__()
            self.l1_coef = l1_coef
            self.W_enc = nn.Linear(d_model, d_dict)
            self.W_dec = nn.Linear(d_dict, d_model, bias=False)
            self.b_dec = nn.Parameter(torch.zeros(d_model))
            self.normalize_decoder_()

        @torch.no_grad()
        def normalize_decoder_(self) -> None:
            # W_dec.weight has shape [d_model, d_dict]; columns are dictionary vectors
            norms = self.W_dec.weight.norm(dim=0, keepdim=True).clamp(min=1e-8)
            self.W_dec.weight.div_(norms)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x_centered = x - self.b_dec
            f = F.relu(self.W_enc(x_centered))
            x_hat = self.W_dec(f) + self.b_dec
            recon_loss = F.mse_loss(x_hat, x)
            l1_loss = self.l1_coef * f.abs().sum(dim=-1).mean()
            return x_hat, f, recon_loss + l1_loss

    class TinyResidualLM(nn.Module):
        """Minimal Mini-GPT-like residual stack for Logit Lens & Activation Patching."""

        def __init__(self, vocab: int = 32, d_model: int = 16, n_layers: int = 4) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, d_model * 2),
                        nn.GELU(),
                        nn.Linear(d_model * 2, d_model),
                    )
                    for _ in range(n_layers)
                ]
            )
            self.ln_f = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)

        def forward_with_cache(
            self, idx: torch.Tensor, patch: tuple[int, torch.Tensor] | None = None
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            h = self.emb(idx)
            cache: list[torch.Tensor] = []
            for layer_idx, block in enumerate(self.blocks):
                h = h + block(h)
                if patch is not None and patch[0] == layer_idx:
                    h = patch[1].clone()
                cache.append(h)
            logits = self.lm_head(self.ln_f(h))
            return logits, cache

    model = TinyResidualLM()
    tokens_clean = torch.tensor([[1, 5, 9]])
    tokens_corrupt = torch.tensor([[2, 6, 9]])

    with torch.no_grad():
        logits_clean, cache_clean = model.forward_with_cache(tokens_clean)
        # Logit Lens: project every layer's last-token residual through ln_f + lm_head
        print("=== Logit Lens Top-1 Token per Layer ===")
        for i, h_l in enumerate(cache_clean):
            probs = F.softmax(model.lm_head(model.ln_f(h_l[:, -1, :])), dim=-1)
            top_p, top_tok = probs.max(dim=-1)
            print(f"  Layer {i}: token={top_tok.item():2d}, p={top_p.item():.4f}")

    # Train SAE on stacked residual activations
    sae = SparseAutoencoder(d_model=16, d_dict=64, l1_coef=5e-3)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-2)
    acts = torch.cat([h.detach().reshape(-1, 16) for h in cache_clean], dim=0)
    for _ in range(50):
        opt.zero_grad()
        _, f, loss = sae(acts)
        loss.backward()
        opt.step()
        sae.normalize_decoder_()

    dead_frac = (f.sum(dim=0) == 0).float().mean().item()
    print(f"\nSAE final loss: {loss.item():.4f} | Dead feature frac: {dead_frac:.2%}")


if __name__ == "__main__":
    main()
