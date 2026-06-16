"""ResLMFFNet-style precision-agriculture segmentation model adapted for thesis-edge.

This is a clean PyTorch adaptation for the existing training pipeline:
- configurable input_channels, so WeedsGalore 5-channel RGB+RE+NIR works;
- configurable num_classes, so 3-class background/crop/weed works;
- returns raw logits [B, num_classes, H, W], no sigmoid/softmax;
- uses lightweight multi-scale input injection, residual SEM-style blocks,
  channel attention, and a lightweight attention decoder.

It is intended as a paper-inspired/reconstructed baseline from ResLMFFNet / LMFFNet,
not a direct verbatim copy of the authors' training code.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int, preferred: int = 8) -> int:
    for groups in range(min(preferred, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBNGELU(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SepConvBNGELU(nn.Module):
    """Depthwise-separable 3x3 + pointwise block for CPU-friendly feature extraction."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
    ):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class InputInjection(nn.Module):
    """Average-pool the raw multispectral input to match intermediate scales."""

    def __init__(self, pool_count: int):
        super().__init__()
        self.pool_count = int(pool_count)
        self.pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.pool_count):
            x = self.pool(x)
        return x


class PMCA(nn.Module):
    """Small channel attention gate used before feature-fusion blocks."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        gate = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        return x * gate


class SEMBUnit(nn.Module):
    """Residual split-extract-merge bottleneck.

    The block first projects to out_channels, splits the feature map into several
    channel groups, processes each group with a different dilation, then merges.
    A residual add is used when shape/channels match; otherwise a 1x1 projection
    is used. This is the core ResLMFFNet adaptation for stable deep SEM-B stacks.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilations: Sequence[int] = (1, 2, 4, 8),
        dropout: float = 0.0,
    ):
        super().__init__()
        if out_channels % len(dilations) != 0:
            raise ValueError(f"out_channels={out_channels} must be divisible by {len(dilations)}")
        self.pre = ConvBNGELU(in_channels, out_channels, kernel_size=1)
        split = out_channels // len(dilations)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    ConvBNGELU(split, split, kernel_size=3, dilation=d, groups=split),
                    ConvBNGELU(split, split, kernel_size=1),
                )
                for d in dilations
            ]
        )
        self.merge = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.act = nn.GELU()
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        y = self.pre(x)
        chunks = torch.chunk(y, len(self.branches), dim=1)
        y = torch.cat([branch(chunk) for branch, chunk in zip(self.branches, chunks)], dim=1)
        y = self.dropout(self.merge(y))
        return self.act(y + residual)


class SEMBStack(nn.Module):
    def __init__(self, channels: int, depth: int, dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.Sequential(*[SEMBUnit(channels, channels, dropout=dropout) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class DownsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNGELU(in_channels, out_channels, kernel_size=3, stride=2),
            SepConvBNGELU(out_channels, out_channels, kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeatureFusionA(nn.Module):
    """First feature fusion: initial features + downsampled raw multispectral input."""

    def __init__(self, feature_channels: int, input_channels: int, out_channels: int):
        super().__init__()
        self.fuse = ConvBNGELU(feature_channels + input_channels, out_channels, kernel_size=1)

    def forward(self, features: torch.Tensor, injected_input: torch.Tensor) -> torch.Tensor:
        injected_input = F.interpolate(injected_input, size=features.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([features, injected_input], dim=1))


class FeatureFusionB(nn.Module):
    """Later feature fusion: feature + PMCA(feature) + downsampled raw input."""

    def __init__(self, feature_channels: int, input_channels: int, out_channels: int):
        super().__init__()
        self.attn = PMCA(feature_channels)
        self.fuse = ConvBNGELU(feature_channels * 2 + input_channels, out_channels, kernel_size=1)

    def forward(self, features: torch.Tensor, injected_input: torch.Tensor) -> torch.Tensor:
        injected_input = F.interpolate(injected_input, size=features.shape[-2:], mode="bilinear", align_corners=False)
        attended = self.attn(features)
        return self.fuse(torch.cat([features, attended, injected_input], dim=1))


class MADDecoder(nn.Module):
    """Lightweight multiscale attention decoder.

    It fuses H/4 and H/8 features, applies a cheap spatial+channel gate, then
    predicts raw logits and upsamples to input size.
    """

    def __init__(self, c_mid: int, c_low: int, decoder_channels: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.proj_mid = ConvBNGELU(c_mid, decoder_channels, kernel_size=1)
        self.proj_low = ConvBNGELU(c_low, decoder_channels, kernel_size=1)
        self.channel_gate = PMCA(decoder_channels)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            SepConvBNGELU(decoder_channels, decoder_channels, kernel_size=3),
            nn.Dropout2d(dropout),
            SepConvBNGELU(decoder_channels, decoder_channels, kernel_size=3),
        )
        self.head = nn.Conv2d(decoder_channels, num_classes, kernel_size=1)

    def forward(self, mid: torch.Tensor, low: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        mid = self.proj_mid(mid)
        low = self.proj_low(low)
        low = F.interpolate(low, size=mid.shape[-2:], mode="bilinear", align_corners=False)
        fused = mid + low
        fused = self.channel_gate(fused)
        max_map = torch.amax(fused, dim=1, keepdim=True)
        avg_map = torch.mean(fused, dim=1, keepdim=True)
        fused = fused * self.spatial_gate(torch.cat([max_map, avg_map], dim=1)) + fused
        logits = self.head(self.refine(fused))
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class ResLMFFNetAgri(nn.Module):
    """ResLMFFNet-style lightweight real-time agriculture segmenter.

    Default shape for WeedsGalore:
      input  [B, 5, H, W]
      output [B, 3, H, W]

    The model uses multiscale input injection, residual SEM-B stacks, PMCA
    attention, and MAD-style lightweight decoding.
    """

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 5,
        channels: Sequence[int] = (32, 64, 128),
        sem_depths: Sequence[int] = (3, 6),
        decoder_channels: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if len(channels) != 3:
            raise ValueError("channels must have exactly three values: H/2, H/4, H/8 widths")
        if len(sem_depths) != 2:
            raise ValueError("sem_depths must have exactly two values: H/4 and H/8 depths")
        c1, c2, c3 = [int(c) for c in channels]
        d1, d2 = [int(d) for d in sem_depths]

        self.inject1 = InputInjection(1)  # H/2
        self.inject2 = InputInjection(2)  # H/4
        self.inject3 = InputInjection(3)  # H/8

        self.stem = nn.Sequential(
            ConvBNGELU(input_channels, c1, kernel_size=3, stride=2),
            SepConvBNGELU(c1, c1, kernel_size=3),
            SepConvBNGELU(c1, c1, kernel_size=3),
        )
        self.ffm_a = FeatureFusionA(c1, input_channels, c1)

        self.down1 = DownsampleBlock(c1, c2)
        self.sem1 = SEMBStack(c2, depth=d1, dropout=dropout * 0.5)
        self.ffm_b1 = FeatureFusionB(c2, input_channels, c2)

        self.down2 = DownsampleBlock(c2, c3)
        self.sem2 = SEMBStack(c3, depth=d2, dropout=dropout * 0.5)
        self.ffm_b2 = FeatureFusionB(c3, input_channels, c3)

        self.decoder = MADDecoder(c_mid=c2, c_low=c3, decoder_channels=decoder_channels, num_classes=num_classes, dropout=dropout)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_size = x.shape[-2:]

        inj1 = self.inject1(x)
        inj2 = self.inject2(x)
        inj3 = self.inject3(x)

        f1 = self.stem(x)          # H/2
        f1 = self.ffm_a(f1, inj1)  # H/2

        f2 = self.down1(f1)        # H/4
        f2 = self.sem1(f2)         # residual SEM-B stack
        f2 = self.ffm_b1(f2, inj2) # H/4

        f3 = self.down2(f2)        # H/8
        f3 = self.sem2(f3)         # deeper residual SEM-B stack
        f3 = self.ffm_b2(f3, inj3) # H/8

        return self.decoder(f2, f3, output_size=output_size)


def build_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    _ = pretrained
    return ResLMFFNetAgri(num_classes=num_classes, input_channels=input_channels, **kwargs)


if __name__ == "__main__":
    model = build_model(num_classes=3, input_channels=5)
    x = torch.randn(1, 5, 256, 256)
    with torch.inference_mode():
        y = model(x)
    print("output", tuple(y.shape))
    print("params", sum(p.numel() for p in model.parameters()))
