"""
Production PyTorch LoRA, DoRA & HuggingFace PEFT QLoRA Configuration
-------------------------------------------------------------------
Shows:
1. Clean `nn.Module` implementation of `LoRALinear` with `.merge()` and
   output parity assertion (<1e-6).
2. `DoRALinear` (Weight-Decomposed Low-Rank Adaptation) separating magnitude `m`
   from normalized direction `(W_0 + dW) / ||W_0 + dW||_c`.
3. Production `BitsAndBytesConfig` (NF4 + Double Quant) + `LoraConfig` targeting
   all attention AND MLP linear projections.
"""

from __future__ import annotations

import math

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = object  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


class PyTorchLoRALinear(nn.Module if torch is not None else object):
    """Drop-in replacement for nn.Linear with frozen base weight + trainable B @ A."""

    def __init__(self, in_features: int, out_features: int, r: int = 8, lora_alpha: float = 16.0) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad_(False)

        self.r = r
        self.scaling = lora_alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        if self.merged:
            return self.base(x)
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        # W_merged = W_0 + (alpha / r) * (B @ A)
        self.base.weight.add_((self.lora_B @ self.lora_A) * self.scaling)
        self.merged = True


class PyTorchDoRALinear(nn.Module if torch is not None else object):
    """
    DoRA (Liu et al., 2024): decouples magnitude vector `m` [out_features, 1]
    from the normalized directional matrix `(W_0 + scale * B @ A) / ||...||_col`.
    """

    def __init__(self, in_features: int, out_features: int, r: int = 8, lora_alpha: float = 16.0) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad_(False)
        self.scaling = lora_alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # Initialize magnitude to match initial row norms of W_0
        self.m = nn.Parameter(self.base.weight.norm(p=2, dim=1, keepdim=True).clone())

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        adapted_w = self.base.weight + (self.lora_B @ self.lora_A) * self.scaling
        col_norm = adapted_w.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
        directional = adapted_w / col_norm
        effective_w = self.m * directional
        return F.linear(x, effective_w)


def build_production_qlora_configs() -> dict:
    """
    Reference configuration for QLoRA on a 7B-70B Llama/Qwen model using
    HuggingFace `transformers` + `peft` + `bitsandbytes`.
    """
    return {
        "bnb_config": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
        },
        "lora_config": {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            # Target ALL linear layers (Attention + MLP), not just q_proj/v_proj!
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        },
        "optimizer": "paged_adamw_8bit",
    }


def demo_pytorch() -> None:
    if torch is None:
        print("PyTorch not installed. Reference QLoRA config:")
        print(build_production_qlora_configs())
        return

    torch.manual_seed(7)
    layer = PyTorchLoRALinear(32, 16, r=4, lora_alpha=8.0)
    opt = torch.optim.AdamW([p for p in layer.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randn(4, 32)
    target = torch.randn(4, 16)

    for _ in range(30):
        opt.zero_grad()
        loss = F.mse_loss(layer(x), target)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pre = layer(x)
        layer.merge()
        post = layer(x)
        diff = (pre - post).abs().max().item()
        assert diff < 1e-6, f"Parity failed: {diff}"
        print(f"PyTorch LoRA merge parity max diff: {diff:.2e} (< 1e-6)")


if __name__ == "__main__":
    demo_pytorch()
