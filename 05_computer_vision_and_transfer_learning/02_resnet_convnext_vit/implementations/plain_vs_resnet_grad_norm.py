"""20-layer PlainNet vs Pre-Activation ResNet gradient norm comparison."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PlainBlock(nn.Module):
    """Two 3x3 convs with BN+ReLU and NO skip connection."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        return out


class PreActResBlock(nn.Module):
    """Pre-activation residual block: BN -> ReLU -> Conv -> BN -> ReLU -> Conv + shortcut."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return out + self.shortcut(x)


class CIFAR20Net(nn.Module):
    """20-layer CIFAR-10 style architecture (stem + 3 stages x 3 blocks + head)."""

    def __init__(self, use_residual: bool = True, num_classes: int = 10) -> None:
        super().__init__()
        block_cls = PreActResBlock if use_residual else PlainBlock
        self.stem = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.stage1 = self._make_stage(block_cls, 16, 16, num_blocks=3, stride=1)
        self.stage2 = self._make_stage(block_cls, 16, 32, num_blocks=3, stride=2)
        self.stage3 = self._make_stage(block_cls, 32, 64, num_blocks=3, stride=2)
        self.norm = nn.BatchNorm2d(64)
        self.head = nn.Linear(64, num_classes)

    @staticmethod
    def _make_stage(
        block_cls: type[nn.Module], in_c: int, out_c: int, num_blocks: int, stride: int
    ) -> nn.Sequential:
        layers = [block_cls(in_c, out_c, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(block_cls(out_c, out_c, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = F.relu(self.norm(x))
        x = x.mean(dim=(2, 3))  # Global Average Pooling
        return self.head(x)


def measure_grad_norms() -> None:
    """Compare first-layer gradient norms between 20-layer PlainNet and ResNet."""
    torch.manual_seed(42)
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 10, (16,))

    for name, use_res in [("PlainNet-20", False), ("PreActResNet-20", True)]:
        torch.manual_seed(0)
        model = CIFAR20Net(use_residual=use_res)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        stem_grad = model.stem.weight.grad.norm().item()
        all_grads = [
            p.grad.norm().item() for p in model.parameters() if p.grad is not None
        ]
        mean_grad = sum(all_grads) / len(all_grads)
        print(
            f"{name:16s} | loss={loss.item():.4f} | "
            f"stem_grad_norm={stem_grad:.6f} | mean_grad_norm={mean_grad:.6f}"
        )


if __name__ == "__main__":
    measure_grad_norms()
