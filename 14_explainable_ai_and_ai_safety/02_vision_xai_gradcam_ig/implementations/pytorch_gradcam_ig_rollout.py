"""Production PyTorch Vision XAI: Grad-CAM, Batched Integrated Gradients & ViT Rollout.

Requires: torch
Run:
    python pytorch_gradcam_ig_rollout.py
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
            "For zero-dependency execution, run pure_python_ig_and_gradcam.py instead."
        )
        sys.exit(0)

    class GradCAM:
        """Hook-based Grad-CAM for any nn.Module with a target Conv2d layer."""

        def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
            self.model = model
            self.activations: torch.Tensor | None = None
            self.gradients: torch.Tensor | None = None
            target_layer.register_forward_hook(self._save_activation)
            target_layer.register_full_backward_hook(self._save_gradient)

        def _save_activation(self, _mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            self.activations = out.detach()

        def _save_gradient(
            self, _mod: nn.Module, _grad_in: tuple, grad_out: tuple[torch.Tensor, ...]
        ) -> None:
            self.gradients = grad_out[0].detach()

        def __call__(self, x: torch.Tensor, class_idx: int) -> torch.Tensor:
            self.model.zero_grad()
            logits = self.model(x)
            score = logits[:, class_idx].sum()
            score.backward()

            assert self.activations is not None and self.gradients is not None
            # Global average pooling of gradients over spatial dims (H, W)
            weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
            cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [B, 1, H, W]
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
            cam_min = cam.amin(dim=(2, 3), keepdim=True)
            cam_max = cam.amax(dim=(2, 3), keepdim=True)
            return (cam - cam_min) / (cam_max - cam_min + 1e-8)

    def integrated_gradients(
        model: nn.Module,
        x: torch.Tensor,
        baseline: torch.Tensor,
        class_idx: int,
        steps: int = 50,
    ) -> torch.Tensor:
        """Batched Integrated Gradients in one forward+backward pass."""
        alphas = torch.linspace(1.0 / steps, 1.0, steps, device=x.device).view(-1, 1, 1, 1)
        scaled = baseline + alphas * (x - baseline)  # [steps, C, H, W]
        scaled.requires_grad_(True)
        logits = model(scaled)[:, class_idx].sum()
        grads = torch.autograd.grad(logits, scaled)[0]  # [steps, C, H, W]
        avg_grads = grads.mean(dim=0, keepdim=True)
        return (x - baseline) * avg_grads

    def attention_rollout(attentions: list[torch.Tensor]) -> torch.Tensor:
        """Compute ViT Attention Rollout over a list of [B, Heads, T, T] tensors."""
        b, _, t, _ = attentions[0].shape
        eye = torch.eye(t, device=attentions[0].device).unsqueeze(0).expand(b, -1, -1)
        rollout = eye.clone()
        for attn in attentions:
            mean_heads = attn.mean(dim=1)  # [B, T, T]
            aug = 0.5 * mean_heads + 0.5 * eye
            aug = aug / aug.sum(dim=-1, keepdim=True)
            rollout = torch.bmm(aug, rollout)
        return rollout

    # Quick smoke test on a tiny CNN
    cnn = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 2),
    )
    x = torch.rand(1, 1, 16, 16)
    gcam = GradCAM(cnn, cnn[2])
    heatmap = gcam(x, class_idx=1)
    ig = integrated_gradients(cnn, x, torch.zeros_like(x), class_idx=1, steps=40)
    with torch.no_grad():
        diff = (cnn(x)[0, 1] - cnn(torch.zeros_like(x))[0, 1]).item()
    print("Grad-CAM shape:", tuple(heatmap.shape))
    print(f"IG Completeness: sum={ig.sum().item():.4f} vs F(x)-F(x')={diff:.4f}")


if __name__ == "__main__":
    main()
