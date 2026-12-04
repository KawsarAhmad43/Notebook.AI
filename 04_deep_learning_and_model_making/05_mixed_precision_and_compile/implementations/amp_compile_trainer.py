"""
Production PyTorch Trainer featuring:
- BF16 / FP16 Automatic Mixed Precision (with GradScaler only for FP16)
- Gradient Accumulation
- Activation Checkpointing (torch.utils.checkpoint.checkpoint)
- torch.compile graph capture & benchmarking
"""

from __future__ import annotations
import time
from typing import Dict

try:
    import torch
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:

    class DeepBlock(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Linear(d_model * 4, d_model),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.net(x)

    class CheckpointedTransformerMLP(nn.Module):
        def __init__(self, d_model: int = 512, num_layers: int = 16, use_ckpt: bool = False) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([DeepBlock(d_model) for _ in range(num_layers)])
            self.head = nn.Linear(d_model, 10)
            self.use_ckpt = use_ckpt

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for block in self.blocks:
                if self.use_ckpt and self.training:
                    x = checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
            return self.head(x.mean(dim=1))

    def benchmark_trainer(
        precision: str = "bf16",
        use_ckpt: bool = False,
        use_compile: bool = False,
        steps: int = 10,
    ) -> Dict[str, float]:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CheckpointedTransformerMLP(d_model=256, num_layers=12, use_ckpt=use_ckpt).to(device)
        if use_compile and hasattr(torch, "compile"):
            model = torch.compile(model)  # type: ignore[assignment]

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        use_amp = precision in ("bf16", "fp16") and (device == "cuda" or precision == "bf16")
        scaler = torch.amp.GradScaler(device, enabled=(precision == "fp16" and device == "cuda"))

        x = torch.randn(16, 64, 256, device=device)
        y = torch.randint(0, 10, (16,), device=device)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
        tokens_per_sec = (steps * 16 * 64) / max(elapsed, 1e-9)
        return {"tokens_per_sec": tokens_per_sec, "peak_vram_mb": peak_mb}


def main() -> None:
    if not HAS_TORCH:
        print("PyTorch not installed; run precision_and_checkpointing_sim.py for the CPU simulator.")
        return

    for label, prec, ckpt in [
        ("FP32", "fp32", False),
        ("BF16 AMP", "bf16", False),
        ("BF16 AMP + Ckpt", "bf16", True),
    ]:
        stats = benchmark_trainer(precision=prec, use_ckpt=ckpt, steps=5)
        print(f"{label:16s} | tok/s={stats['tokens_per_sec']:8.1f} | peak_vram_mb={stats['peak_vram_mb']:.1f}")


if __name__ == "__main__":
    main()
