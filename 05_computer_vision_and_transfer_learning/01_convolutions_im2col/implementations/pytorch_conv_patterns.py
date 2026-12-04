"""Production PyTorch convolution patterns: Depthwise Separable Conv & FLOP/Param profiling."""

from __future__ import annotations

import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """
    MobileNet-style Depthwise Separable Convolution:
      1. Depthwise 3x3 (groups = in_channels): spatial filtering per channel.
      2. Pointwise 1x1: linear channel mixing.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.depthwise(x)))
        x = self.act(self.bn2(self.pointwise(x)))
        return x


def conv_macs_and_params(
    h_out: int,
    w_out: int,
    c_in: int,
    c_out: int,
    k: int,
    groups: int = 1,
) -> tuple[int, int]:
    """Return (parameter_count, MACs) for a Conv2d layer without bias."""
    params = (c_in // groups) * c_out * k * k
    macs = h_out * w_out * params
    return params, macs


def compare_standard_vs_separable() -> None:
    """Demonstrate parameter and MAC savings + early vs late layer trade-off."""
    c_in, c_out, k, h, w = 256, 256, 3, 28, 28
    std_conv = nn.Conv2d(c_in, c_out, kernel_size=k, padding=1, bias=False)
    sep_conv = DepthwiseSeparableConv(c_in, c_out, kernel_size=k, padding=1)

    std_params, std_macs = conv_macs_and_params(h, w, c_in, c_out, k, groups=1)
    dw_params, dw_macs = conv_macs_and_params(h, w, c_in, c_in, k, groups=c_in)
    pw_params, pw_macs = conv_macs_and_params(h, w, c_in, c_out, 1, groups=1)

    sep_params = dw_params + pw_params
    sep_macs = dw_macs + pw_macs

    print(f"Standard 3x3 Conv:  params={std_params:,}, MACs={std_macs:,}")
    print(f"Depthwise Sep Conv: params={sep_params:,}, MACs={sep_macs:,}")
    print(f"Reduction factor:   {std_macs / sep_macs:.2f}x fewer MACs")

    x = torch.randn(2, c_in, h, w)
    assert std_conv(x).shape == sep_conv(x).shape == (2, c_out, h, w)

    print("\n--- Early Layer vs Late Layer Trap ---")
    early_p, early_m = conv_macs_and_params(224, 224, 3, 64, 3)
    late_p, late_m = conv_macs_and_params(7, 7, 512, 512, 3)
    print(f"Early (224x224, 3->64):   params={early_p:>9,} | MACs={early_m:>12,}")
    print(f"Late  (7x7, 512->512):    params={late_p:>9,} | MACs={late_m:>12,}")


if __name__ == "__main__":
    compare_standard_vs_separable()
