"""PIDNet-S-Agri: PIDNet-S-style real-time segmentation baseline.

Paper-adapted from PIDNet: A Real-time Semantic Segmentation Network Inspired
by PID Controllers (CVPR 2023). The official PIDNet design uses three branches:
P/detail, I/context, and D/boundary, with boundary attention guiding detail and
context fusion. This repo-compatible version keeps that structure but removes
external HRNet-style training dependencies.

Adaptations:
- configurable input_channels and num_classes
- raw logits only; boundary branch is internal guidance, not a returned target
- pure PyTorch modules, no custom ops
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int | None = None, act: bool = True):
        super().__init__()
        if p is None:
            p = k // 2
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNAct(in_ch, out_ch, k=3, s=stride)
        self.conv2 = ConvBNAct(out_ch, out_ch, k=3, s=1, act=False)
        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = ConvBNAct(in_ch, out_ch, k=1, s=stride, p=0, act=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.down is None else self.down(x)
        return self.relu(self.conv2(self.conv1(x)) + identity)


class Bottleneck(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expansion: int = 2):
        super().__init__()
        mid = out_ch // expansion
        self.conv1 = ConvBNAct(in_ch, mid, k=1, p=0)
        self.conv2 = ConvBNAct(mid, mid, k=3, s=stride)
        self.conv3 = ConvBNAct(mid, out_ch, k=1, p=0, act=False)
        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = ConvBNAct(in_ch, out_ch, k=1, s=stride, p=0, act=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.down is None else self.down(x)
        return self.relu(self.conv3(self.conv2(self.conv1(x))) + identity)


class PAPPM(nn.Module):
    """Parallel Aggregation Pyramid Pooling Module, compact PIDNet-style context head."""

    def __init__(self, in_ch: int, branch_ch: int, out_ch: int):
        super().__init__()
        self.scale0 = ConvBNAct(in_ch, branch_ch, k=1, p=0)
        self.scales = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(sz), ConvBNAct(in_ch, branch_ch, k=1, p=0))
            for sz in (1, 2, 4)
        ])
        self.process = nn.ModuleList([ConvBNAct(branch_ch, branch_ch, k=3) for _ in range(4)])
        self.compression = ConvBNAct(branch_ch * 4, out_ch, k=1, p=0)
        self.shortcut = ConvBNAct(in_ch, out_ch, k=1, p=0, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        feats = [self.process[0](self.scale0(x))]
        for idx, scale in enumerate(self.scales, start=1):
            y = F.interpolate(scale(x), size=size, mode="bilinear", align_corners=False)
            feats.append(self.process[idx](y))
        return self.compression(torch.cat(feats, dim=1)) + self.shortcut(x)


class BoundaryAttentionFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.boundary_proj = ConvBNAct(channels, channels, k=3)
        self.fuse = ConvBNAct(channels * 2, channels, k=3)

    def forward(self, detail: torch.Tensor, context: torch.Tensor, boundary: torch.Tensor) -> torch.Tensor:
        context = F.interpolate(context, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        boundary = F.interpolate(boundary, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        gate = torch.sigmoid(self.boundary_proj(boundary))
        guided_detail = detail * (1.0 + gate)
        guided_context = context * (1.0 + gate)
        return self.fuse(torch.cat([guided_detail, guided_context], dim=1))


class PIDNetSAgri(nn.Module):
    def __init__(
        self,
        num_classes: int,
        input_channels: int = 5,
        base_channels: int = 32,
        context_channels: Sequence[int] = (64, 128, 128),
        detail_depth: int = 2,
        context_depths: Sequence[int] = (2, 2, 2),
        boundary_depth: int = 2,
        spp_branch_channels: int = 32,
        dropout: float = 0.05,
    ):
        super().__init__()
        c = int(base_channels)
        c2, c3, c4 = [int(v) for v in context_channels]

        # PIDNet-style stem to 1/4 resolution.
        self.stem = nn.Sequential(
            ConvBNAct(input_channels, c, k=3, s=2),
            ConvBNAct(c, c, k=3, s=2),
        )

        self.detail_branch = self._make_layer(c, c, detail_depth, block=BasicBlock, stride=1)

        self.context1 = self._make_layer(c, c2, context_depths[0], block=Bottleneck, stride=2)   # H/8
        self.context2 = self._make_layer(c2, c3, context_depths[1], block=Bottleneck, stride=2)  # H/16
        self.context3 = self._make_layer(c3, c4, context_depths[2], block=Bottleneck, stride=2)  # H/32
        self.pappm = PAPPM(c4, spp_branch_channels, c)

        self.boundary_branch = self._make_layer(c, c, boundary_depth, block=BasicBlock, stride=1)
        self.context_to_boundary = ConvBNAct(c2, c, k=1, p=0)
        self.boundary_refine = ConvBNAct(c, c, k=3)

        self.fusion = BoundaryAttentionFusion(c)
        self.head = nn.Sequential(
            ConvBNAct(c, c, k=3),
            nn.Dropout2d(dropout),
            nn.Conv2d(c, num_classes, kernel_size=1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, depth: int, block: type[nn.Module], stride: int) -> nn.Sequential:
        layers: list[nn.Module] = [block(in_ch, out_ch, stride=stride)]
        for _ in range(depth - 1):
            layers.append(block(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        stem = self.stem(x)                   # H/4
        detail = self.detail_branch(stem)     # H/4 P branch

        c1 = self.context1(stem)              # H/8
        c2 = self.context2(c1)                # H/16
        c3 = self.context3(c2)                # H/32
        context = self.pappm(c3)              # H/32 -> compact context

        boundary = self.boundary_branch(stem)
        boundary = boundary + F.interpolate(self.context_to_boundary(c1), size=boundary.shape[-2:], mode="bilinear", align_corners=False)
        boundary = self.boundary_refine(boundary)

        fused = self.fusion(detail, context, boundary)
        logits = self.head(fused)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


def build_model(num_classes: int, input_channels: int = 5, pretrained: bool = False, **kwargs) -> nn.Module:
    _ = pretrained
    return PIDNetSAgri(num_classes=num_classes, input_channels=input_channels, **kwargs)
