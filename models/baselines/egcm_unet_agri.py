"""EGCM-UNet-Agri: edge-guided CNN-Mamba U-Net adaptation.

Paper-reconstructed from:
"EGCM-UNet: Edge Guided Hybrid CNN-Mamba UNet for farmland remote
sensing image semantic segmentation" (Geocarto International, 2024/2025).

This implementation keeps the paper-facing ideas but adapts them to this repo:
- configurable 5-channel multispectral input for WeedsGalore;
- raw 3-class segmentation logits, no sigmoid/softmax;
- no custom CUDA dependency;
- a CPU-portable VSS/Mamba-style gated directional sequence mixer in the
  MaUNet bottleneck. It is not an official selective-scan implementation.

Core modules mirrored from the paper description:
- ORCEB: Oriented Residual Convolutional Edge Branch;
- MaUNet/VSS: hybrid CNN + Mamba-style long-range context block;
- EGSAM: Edge-Guided Semantic Aggregation Module.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int, preferred: int = 8) -> int:
    for groups in range(min(preferred, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        layers: list[nn.Module] = [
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
            nn.GroupNorm(_group_count(out_channels), out_channels),
        ]
        if act:
            layers.append(nn.GELU())
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvGNAct(in_channels, in_channels, kernel_size=kernel_size, groups=in_channels),
            ConvGNAct(in_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            DepthwiseSeparableConv(channels, channels),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            ConvGNAct(channels, channels, kernel_size=1, act=False),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class EncoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, depth: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.down = ConvGNAct(in_channels, out_channels, kernel_size=3, stride=2)
        self.blocks = nn.Sequential(*[ResidualConvBlock(out_channels, dropout=dropout) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.down(x))


class OrientedResidualConv(nn.Module):
    """Learnable oriented convolution block used inside ORCEB.

    It approximates the paper's oriented residual edge extraction by combining
    horizontal, vertical, diagonal-ish and standard local branches.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.horizontal = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )
        self.vertical = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(5, 1), padding=(2, 0), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )
        self.diag_a = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )
        self.diag_b = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branches = [self.horizontal(x), self.vertical(x), self.diag_a(x), self.diag_b(x)]
        return x + self.fuse(torch.cat(branches, dim=1))


class ORCEB(nn.Module):
    """Oriented Residual Convolutional Edge Branch.

    Produces a reusable high-resolution edge feature map and an optional edge
    logit. The edge logit is used internally as an attention cue; the model
    still returns only segmentation logits for compatibility with the pipeline.
    """

    def __init__(self, input_channels: int, edge_channels: int = 24, depth: int = 2) -> None:
        super().__init__()
        self.stem = ConvGNAct(input_channels, edge_channels, kernel_size=3)
        self.blocks = nn.Sequential(*[OrientedResidualConv(edge_channels) for _ in range(depth)])
        self.refine = DepthwiseSeparableConv(edge_channels, edge_channels)
        self.edge_head = nn.Conv2d(edge_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        edge = self.refine(self.blocks(self.stem(x)))
        edge_logit = self.edge_head(edge)
        return edge, edge_logit


class DirectionalVSSMixer(nn.Module):
    """CPU-portable VSS/Mamba-style directional sequence mixer.

    It is intentionally lightweight and dependency-free. It scans the feature
    map along rows and columns with depthwise Conv1d, then fuses both contexts
    with a gated residual projection.
    """

    def __init__(
        self,
        channels: int,
        expand_ratio: float = 1.5,
        kernel_size: int = 7,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = max(channels, int(round(channels * expand_ratio)))
        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, hidden * 2)
        self.row_conv = nn.Conv1d(hidden, hidden, kernel_size=kernel_size, padding=kernel_size // 2, groups=hidden)
        self.col_conv = nn.Conv1d(hidden, hidden, kernel_size=kernel_size, padding=kernel_size // 2, groups=hidden)
        self.out_proj = nn.Linear(hidden, channels)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.ffn = nn.Sequential(
            ConvGNAct(channels, hidden, kernel_size=1),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            ConvGNAct(hidden, channels, kernel_size=1, act=False),
        )
        self.ffn_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        b, c, h, w = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        mixed, gate = self.in_proj(self.norm(tokens)).chunk(2, dim=-1)
        hidden = mixed.shape[-1]

        # Row scan: B*H, hidden, W
        row = mixed.reshape(b, h, w, hidden).permute(0, 1, 3, 2).reshape(b * h, hidden, w)
        row = self.row_conv(row).reshape(b, h, hidden, w).permute(0, 1, 3, 2)

        # Column scan: B*W, hidden, H
        col = mixed.reshape(b, h, w, hidden).permute(0, 2, 3, 1).reshape(b * w, hidden, h)
        col = self.col_conv(col).reshape(b, w, hidden, h).permute(0, 3, 1, 2)

        mixed_2d = (row + col).reshape(b, h * w, hidden) * 0.5
        mixed_2d = F.gelu(mixed_2d) * torch.sigmoid(gate)
        mixed_2d = self.drop(self.out_proj(mixed_2d))
        mixed_2d = mixed_2d.reshape(b, h, w, c).permute(0, 3, 1, 2)

        x = residual + self.scale * mixed_2d
        return self.act(x + self.ffn_scale * self.ffn(x))


class MaUNetBlock(nn.Module):
    """CNN + VSS/Mamba-style bottleneck block."""

    def __init__(self, channels: int, depth: int = 2, expand_ratio: float = 1.5, dropout: float = 0.0) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        for _ in range(depth):
            blocks.append(ResidualConvBlock(channels, dropout=dropout))
            blocks.append(DirectionalVSSMixer(channels, expand_ratio=expand_ratio, dropout=dropout))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class EGSAM(nn.Module):
    """Edge-Guided Semantic Aggregation Module."""

    def __init__(self, semantic_channels: int, edge_channels: int, out_channels: int) -> None:
        super().__init__()
        self.semantic_proj = ConvGNAct(semantic_channels, out_channels, kernel_size=1)
        self.edge_proj = ConvGNAct(edge_channels, out_channels, kernel_size=1)
        self.gate = nn.Sequential(
            ConvGNAct(out_channels * 2 + 1, out_channels, kernel_size=3),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.refine = DepthwiseSeparableConv(out_channels, out_channels)

    def forward(self, semantic: torch.Tensor, edge: torch.Tensor, edge_logit: torch.Tensor) -> torch.Tensor:
        edge = F.interpolate(edge, size=semantic.shape[-2:], mode="bilinear", align_corners=False)
        edge_logit = F.interpolate(edge_logit, size=semantic.shape[-2:], mode="bilinear", align_corners=False)
        sem = self.semantic_proj(semantic)
        edg = self.edge_proj(edge)
        gate = self.gate(torch.cat([sem, edg, torch.sigmoid(edge_logit)], dim=1))
        return self.refine(sem + gate * edg)


class DecoderStage(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, edge_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up_proj = ConvGNAct(in_channels, out_channels, kernel_size=1)
        self.skip_proj = ConvGNAct(skip_channels, out_channels, kernel_size=1)
        self.edge_fuse = EGSAM(out_channels, edge_channels, out_channels)
        self.refine = nn.Sequential(
            DepthwiseSeparableConv(out_channels, out_channels),
            ResidualConvBlock(out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor, edge: torch.Tensor, edge_logit: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up_proj(x) + self.skip_proj(skip)
        x = self.edge_fuse(x, edge, edge_logit)
        return self.refine(x)


class EGCMUNetAgri(nn.Module):
    """EGCM-UNet style segmentation model adapted to 5-channel agriculture data."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 5,
        channels: Sequence[int] = (32, 64, 128, 192),
        edge_channels: int = 24,
        encoder_depths: Sequence[int] = (1, 1, 2, 2),
        mamba_depth: int = 2,
        mamba_expand_ratio: float = 1.5,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("EGCMUNetAgri expects four channel stages, e.g. (32,64,128,192).")
        if len(encoder_depths) != 4:
            raise ValueError("encoder_depths must have four entries.")
        c1, c2, c3, c4 = [int(c) for c in channels]

        self.orceb = ORCEB(input_channels=input_channels, edge_channels=edge_channels, depth=2)
        self.stem = nn.Sequential(
            ConvGNAct(input_channels, c1, kernel_size=3),
            ResidualConvBlock(c1, dropout=dropout),
        )
        self.enc1 = EncoderStage(c1, c1, depth=int(encoder_depths[0]), dropout=dropout)  # H/2
        self.enc2 = EncoderStage(c1, c2, depth=int(encoder_depths[1]), dropout=dropout)  # H/4
        self.enc3 = EncoderStage(c2, c3, depth=int(encoder_depths[2]), dropout=dropout)  # H/8
        self.enc4 = EncoderStage(c3, c4, depth=int(encoder_depths[3]), dropout=dropout)  # H/16

        self.maunet = MaUNetBlock(c4, depth=mamba_depth, expand_ratio=mamba_expand_ratio, dropout=dropout)

        self.dec3 = DecoderStage(c4, c3, edge_channels, c3)
        self.dec2 = DecoderStage(c3, c2, edge_channels, c2)
        self.dec1 = DecoderStage(c2, c1, edge_channels, c1)
        self.dec0 = DecoderStage(c1, c1, edge_channels, c1)

        self.head = nn.Sequential(
            DepthwiseSeparableConv(c1, c1),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(c1, num_classes, kernel_size=1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.GroupNorm, nn.LayerNorm)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        edge, edge_logit = self.orceb(x)

        f0 = self.stem(x)      # H
        f1 = self.enc1(f0)     # H/2
        f2 = self.enc2(f1)     # H/4
        f3 = self.enc3(f2)     # H/8
        f4 = self.enc4(f3)     # H/16

        y = self.maunet(f4)
        y = self.dec3(y, f3, edge, edge_logit)
        y = self.dec2(y, f2, edge, edge_logit)
        y = self.dec1(y, f1, edge, edge_logit)
        y = self.dec0(y, f0, edge, edge_logit)
        logits = self.head(y)
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        return logits


def build_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    _ = pretrained
    return EGCMUNetAgri(num_classes=num_classes, input_channels=input_channels, **kwargs)
