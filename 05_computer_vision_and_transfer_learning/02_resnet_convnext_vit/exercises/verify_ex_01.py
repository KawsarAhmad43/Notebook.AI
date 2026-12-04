"""Verification script for Exercise 05.2.1 (ResNet & ViT Patchifier)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ex_01_resnet_vs_plainnet import PreActResBlock, ViTPatchEmbed


def _make_20_layer_net(use_res: bool) -> nn.Module:
    class Plain(nn.Module):
        def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
            self.b1 = nn.BatchNorm2d(out_c)
            self.c2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
            self.b2 = nn.BatchNorm2d(out_c)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))))

    blk = PreActResBlock if use_res else Plain
    layers: list[nn.Module] = [nn.Conv2d(3, 16, 3, padding=1, bias=False)]
    for c_in, c_out, s in [(16, 16, 1), (16, 32, 2), (32, 64, 2)]:
        layers.append(blk(c_in, c_out, stride=s))
        layers.append(blk(c_out, c_out, stride=1))
        layers.append(blk(c_out, c_out, stride=1))
    return nn.Sequential(*layers)


def run_tests() -> None:
    # 1. PreActResBlock shape checks (identity & downsampling)
    b1 = PreActResBlock(16, 16, stride=1)
    x1 = torch.randn(2, 16, 32, 32)
    assert b1(x1).shape == (2, 16, 32, 32), "Identity block shape mismatch"

    b2 = PreActResBlock(16, 32, stride=2)
    assert b2(x1).shape == (2, 32, 16, 16), "Downsampling block shape mismatch"

    # 2. Gradient norm comparison: ResNet-20 stem grad must exceed PlainNet-20
    torch.manual_seed(7)
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))

    plain = _make_20_layer_net(use_res=False)
    res = _make_20_layer_net(use_res=True)

    for net in (plain, res):
        feats = net(x).mean(dim=(2, 3))
        loss = F.cross_entropy(feats[:, :10], y)
        loss.backward()

    plain_stem_grad = plain[0].weight.grad.norm().item()
    res_stem_grad = res[0].weight.grad.norm().item()
    assert res_stem_grad > plain_stem_grad, (
        f"Expected ResNet stem grad ({res_stem_grad:.6f}) > "
        f"PlainNet stem grad ({plain_stem_grad:.6f})"
    )

    # 3. ViTPatchEmbed shape check
    patcher = ViTPatchEmbed(img_size=224, patch_size=16, in_chans=3, embed_dim=192)
    img = torch.randn(2, 3, 224, 224)
    tokens = patcher(img)
    assert tokens.shape == (2, 197, 192), f"Expected (2, 197, 192), got {tokens.shape}"

    print(
        f"ALL TESTS PASSED for Ex 05.2.1! "
        f"(PlainNet stem grad={plain_stem_grad:.6f}, ResNet stem grad={res_stem_grad:.6f})"
    )


if __name__ == "__main__":
    run_tests()
