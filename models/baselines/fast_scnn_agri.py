"""Fast-SCNN-Agri: repo-compatible Fast-SCNN adaptation for crop/weed segmentation.

Paper-reconstructed from Fast-SCNN: Fast Semantic Segmentation Network
(Poudel, Liwicki, Cipolla, BMVC 2019). This implementation follows the
canonical Fast-SCNN design: learning-to-downsample, global feature extractor
with inverted residual bottlenecks and pyramid pooling, feature fusion, and a
lightweight depthwise-separable classifier.

Adaptations for this thesis repo:
- configurable input_channels (5 for WeedsGalore RGB+RE+NIR)
- configurable num_classes (3 background/crop/weed)
- raw logits [B, C, H, W], no sigmoid/softmax
- pure PyTorch, no external dependencies
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int | None = None, groups: int = 1):
        super().__init__()
        if p is None:
            p = k // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(in_ch, in_ch, k=3, s=stride, groups=in_ch),
            ConvBNAct(in_ch, out_ch, k=1, s=1, p=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LinearBottleneck(nn.Module):
    """MobileNetV2-style inverted residual bottleneck used in Fast-SCNN."""

    def __init__(self, in_ch: int, out_ch: int, stride: int, expansion: int = 6):
        super().__init__()
        hidden = in_ch * expansion
        self.use_residual = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            ConvBNAct(in_ch, hidden, k=1, s=1, p=0),
            ConvBNAct(hidden, hidden, k=3, s=stride, groups=hidden),
            nn.Conv2d(hidden, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        return x + y if self.use_residual else y


class PyramidPooling(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, sizes: Sequence[int] = (1, 2, 3, 6)):
        super().__init__()
        inter = max(8, in_ch // 4)
        self.paths = nn.ModuleList([ConvBNAct(in_ch, inter, k=1, p=0) for _ in sizes])
        self.sizes = tuple(sizes)
        self.fuse = ConvBNAct(in_ch + inter * len(self.sizes), out_ch, k=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        outs = [x]
        for pool_size, path in zip(self.sizes, self.paths):
            pooled = F.adaptive_avg_pool2d(x, output_size=(pool_size, pool_size))
            outs.append(F.interpolate(path(pooled), size=size, mode="bilinear", align_corners=False))
        return self.fuse(torch.cat(outs, dim=1))


class LearningToDownsample(nn.Module):
    def __init__(self, input_channels: int, channels: Sequence[int]):
        super().__init__()
        c1, c2, c3 = channels
        self.block = nn.Sequential(
            ConvBNAct(input_channels, c1, k=3, s=2),
            DepthwiseSeparableConv(c1, c2, stride=2),
            DepthwiseSeparableConv(c2, c3, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class GlobalFeatureExtractor(nn.Module):
    def __init__(
        self,
        in_ch: int,
        block_channels: Sequence[int] = (64, 96, 128),
        block_repeats: Sequence[int] = (3, 3, 3),
        expansion: int = 6,
        ppm_out: int = 128,
    ):
        super().__init__()
        c4, c5, c6 = [int(v) for v in block_channels]
        n4, n5, n6 = [int(v) for v in block_repeats]

        layers: list[nn.Module] = []
        prev = in_ch
        for i, (out_ch, repeats) in enumerate([(c4, n4), (c5, n5), (c6, n6)]):
            stride = 2 if i > 0 else 1
            layers.append(LinearBottleneck(prev, out_ch, stride=stride, expansion=expansion))
            for _ in range(repeats - 1):
                layers.append(LinearBottleneck(out_ch, out_ch, stride=1, expansion=expansion))
            prev = out_ch
        self.bottlenecks = nn.Sequential(*layers)
        self.ppm = PyramidPooling(prev, ppm_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ppm(self.bottlenecks(x))


class FeatureFusionModule(nn.Module):
    def __init__(self, high_ch: int, low_ch: int, out_ch: int):
        super().__init__()
        self.low_proj = ConvBNAct(low_ch, out_ch, k=1, p=0)
        self.high_proj = nn.Sequential(
            ConvBNAct(high_ch, high_ch, k=3, groups=high_ch),
            nn.Conv2d(high_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, high: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        return self.relu(self.high_proj(high) + self.low_proj(low))


class FastSCNNAgriculture(nn.Module):
    def __init__(
        self,
        num_classes: int,
        input_channels: int = 5,
        downsample_channels: Sequence[int] = (32, 48, 64),
        global_channels: Sequence[int] = (64, 96, 128),
        global_repeats: Sequence[int] = (3, 3, 3),
        fusion_channels: int = 128,
        classifier_channels: int = 128,
        expansion: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.learning_to_downsample = LearningToDownsample(input_channels, downsample_channels)
        self.global_feature_extractor = GlobalFeatureExtractor(
            downsample_channels[-1],
            block_channels=global_channels,
            block_repeats=global_repeats,
            expansion=expansion,
            ppm_out=fusion_channels,
        )
        self.feature_fusion = FeatureFusionModule(fusion_channels, downsample_channels[-1], fusion_channels)
        self.classifier = nn.Sequential(
            DepthwiseSeparableConv(fusion_channels, classifier_channels),
            DepthwiseSeparableConv(classifier_channels, classifier_channels),
            nn.Dropout2d(dropout),
            nn.Conv2d(classifier_channels, num_classes, kernel_size=1),
        )
        self.apply(self._init_weights)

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
        low = self.learning_to_downsample(x)      # H/8
        high = self.global_feature_extractor(low) # H/32-ish
        fused = self.feature_fusion(high, low)    # H/8
        logits = self.classifier(fused)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


def build_model(num_classes: int, input_channels: int = 5, pretrained: bool = False, **kwargs) -> nn.Module:
    _ = pretrained
    return FastSCNNAgriculture(num_classes=num_classes, input_channels=input_channels, **kwargs)
