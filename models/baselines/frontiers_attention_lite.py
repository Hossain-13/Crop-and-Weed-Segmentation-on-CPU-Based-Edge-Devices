"""Attention-aided lightweight crop/weed segmentation network.

Paper-reconstructed from:
"Attention-aided lightweight networks friendly to smart weeding robot hardware
resources for crops and weeds semantic segmentation" (Frontiers in Plant
Science, 2023).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int, preferred: int = 4) -> int:
    for groups in range(min(preferred, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBNGELU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvGNGELU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DualAttentionBlock(nn.Module):
    """External-attention branch plus fast 1D channel-attention residual branch."""

    def __init__(self, channels: int, memory_ratio: int = 4):
        super().__init__()
        memory_channels = channels * memory_ratio
        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )
        self.memory_k = nn.Parameter(torch.empty(memory_channels, channels))
        self.memory_v = nn.Parameter(torch.empty(memory_channels, channels))
        self.channel_conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.post = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )
        self.act = nn.GELU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.memory_k)
        nn.init.xavier_uniform_(self.memory_v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        external_input = self.pre(x)
        tokens = external_input.flatten(2).transpose(1, 2)
        attention = torch.matmul(tokens, self.memory_k.t())
        attention = torch.softmax(attention, dim=-1)
        external = torch.matmul(attention, self.memory_v)
        external = external.transpose(1, 2).reshape(b, c, h, w)

        pooled = F.adaptive_avg_pool2d(x, 1).flatten(2).transpose(1, 2)
        channel_gate = torch.sigmoid(self.channel_conv(pooled).transpose(1, 2).view(b, c, 1, 1))
        channel_residual = x * channel_gate

        return self.act(self.post(external + channel_residual + x))


class RefinementDilatedConvBlock(nn.Module):
    """RDC block with split channels and parallel dilated 3x3 convolutions."""

    def __init__(self, in_channels: int, out_channels: int, dilations: Sequence[int] = (1, 2, 5, 8)):
        super().__init__()
        if in_channels % len(dilations) != 0:
            raise ValueError(f"RDC in_channels={in_channels} must be divisible by {len(dilations)}")
        split_channels = in_channels // len(dilations)
        self.branches = nn.ModuleList(
            [
                nn.Conv2d(
                    split_channels,
                    split_channels,
                    kernel_size=3,
                    padding=dilation,
                    dilation=dilation,
                    bias=False,
                )
                for dilation in dilations
            ]
        )
        self.merge = ConvGNGELU(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.chunk(x, len(self.branches), dim=1)
        mixed = [branch(chunk) for branch, chunk in zip(self.branches, chunks)]
        return self.merge(torch.cat(mixed, dim=1))


class EncoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_rdc: bool):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.attention = DualAttentionBlock(in_channels)
        self.extract = (
            RefinementDilatedConvBlock(in_channels, out_channels)
            if use_rdc
            else ConvBNGELU(in_channels, out_channels, kernel_size=3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.attention(x)
        return self.extract(x)


class SpatialConnectivityAttention(nn.Module):
    """SCA gate with one shared dilated spatial convolution for all stages."""

    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=9, dilation=3, bias=False)

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        gated = []
        for feature in features:
            max_map = torch.amax(feature, dim=1, keepdim=True)
            avg_map = torch.mean(feature, dim=1, keepdim=True)
            gate = torch.sigmoid(self.spatial(torch.cat([max_map, avg_map], dim=1)))
            gated.append(feature * gate + feature)
        return gated


class DecoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBNGELU(in_channels, out_channels, kernel_size=3)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(x) + skip


class FrontiersAttentionLite(nn.Module):
    def __init__(
        self,
        num_classes: int,
        input_channels: int = 3,
        channels: Sequence[int] = (8, 16, 24, 32, 48, 64),
    ):
        super().__init__()
        if len(channels) != 6:
            raise ValueError("FrontiersAttentionLite expects exactly six channel stages.")
        c1, c2, c3, c4, c5, c6 = [int(ch) for ch in channels]
        self.stem = ConvBNGELU(input_channels, c1, kernel_size=3)
        self.enc2 = EncoderStage(c1, c2, use_rdc=False)
        self.enc3 = EncoderStage(c2, c3, use_rdc=False)
        self.enc4 = EncoderStage(c3, c4, use_rdc=True)
        self.enc5 = EncoderStage(c4, c5, use_rdc=True)
        self.enc6 = EncoderStage(c5, c6, use_rdc=True)
        self.sca = SpatialConnectivityAttention()

        self.bottleneck = ConvBNGELU(c6, c6, kernel_size=3)
        self.dec5 = DecoderStage(c6, c5)
        self.dec4 = DecoderStage(c5, c4)
        self.dec3 = DecoderStage(c4, c3)
        self.dec2 = DecoderStage(c3, c2)
        self.dec1 = DecoderStage(c2, c1)
        self.refine = ConvBNGELU(c1, c1, kernel_size=3)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        f1 = self.stem(x)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        f4 = self.enc4(f3)
        f5 = self.enc5(f4)
        f6 = self.enc6(f5)
        g1, g2, g3, g4, g5, g6 = self.sca([f1, f2, f3, f4, f5, f6])

        y = self.bottleneck(g6)
        y = self.dec5(y, g5)
        y = self.dec4(y, g4)
        y = self.dec3(y, g3)
        y = self.dec2(y, g2)
        y = self.dec1(y, g1)
        logits = self.head(self.refine(y))
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        return logits


def build_model(
    num_classes: int,
    input_channels: int = 3,
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    _ = pretrained
    return FrontiersAttentionLite(num_classes=num_classes, input_channels=input_channels, **kwargs)

