"""Milioto/Bonnet-style crop-weed segmentation CNN adapted for this repo.

Paper-reconstructed from:
    Milioto, Lottes, and Stachniss, "Real-time Semantic Segmentation of
    Crop and Weed for Precision Agriculture Robots Leveraging Background
    Knowledge in CNNs", ICRA 2018.

The original paper used RGB-derived vegetation/background-knowledge channels
(ExG, ExR, CIVE, NDI, HSV-derived cues, derivatives) and a compact
SegNet/ENet-inspired encoder-decoder with residual separable bottlenecks.

This adaptation is intentionally dependency-light and pipeline-safe:
    * supports input_channels=5 for WeedsGalore multispectral input
    * supports input_channels=3 for RGB smoke tests
    * computes differentiable vegetation/index/edge cues inside PyTorch
    * uses max-pooling indices + unpooling like the paper's SegNet-style decoder
    * returns raw logits [B, num_classes, H, W]
    * no sigmoid/softmax inside the model
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F


_EPS = 1.0e-6


def _group_count(channels: int, preferred: int = 8) -> int:
    for groups in range(min(preferred, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNReLU(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        dilation: int = 1,
    ) -> None:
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
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SeparableConvGNReLU(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=in_channels,
                bias=False,
            ),
            nn.GroupNorm(_group_count(in_channels), in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualSeparableBottleneck(nn.Module):
    """Residual separable bottleneck inspired by the paper's efficient block.

    The block reduces channels with 1x1, applies depthwise separable spatial
    filtering, expands back with 1x1, and adds the residual when shapes match.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 2,
        dilation: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.reduce = ConvGNReLU(channels, hidden, kernel_size=1)
        self.spatial = ConvGNReLU(
            hidden,
            hidden,
            kernel_size=3,
            groups=hidden,
            dilation=dilation,
        )
        self.expand = nn.Sequential(
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.reduce(x)
        y = self.spatial(y)
        y = self.dropout(self.expand(y))
        return self.act(x + y)


class BackgroundKnowledgeStem(nn.Module):
    """Compute paper-style vegetation/background-knowledge cue channels.

    The original paper concatenated RGB with ExG, ExR, CIVE, NDI, HSV and
    derivative channels before the CNN. This version computes a safe subset
    inside PyTorch. For 5-channel WeedsGalore input, it also adds NDVI/NDRE-like
    cues from the red-edge/NIR bands when available.
    """

    def __init__(self, input_channels: int, use_multispectral_indices: bool = True) -> None:
        super().__init__()
        self.input_channels = int(input_channels)
        self.use_multispectral_indices = bool(use_multispectral_indices)

        sobel_x = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]
        ).unsqueeze(0)
        sobel_y = torch.tensor(
            [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]
        ).unsqueeze(0)
        laplace = torch.tensor(
            [[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]
        ).unsqueeze(0)
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)
        self.register_buffer("laplace", laplace, persistent=False)

        # raw input + RGB cues + simple HSV-like cues + edge cues + optional MS cues
        base = self.input_channels + 7 + 3
        if self.input_channels >= 5 and self.use_multispectral_indices:
            base += 2
        self.out_channels = base

    @staticmethod
    def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        return num / den.clamp_min(_EPS)

    def _edge_maps(self, cue: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sobel_x = self.sobel_x.to(device=cue.device, dtype=cue.dtype)
        sobel_y = self.sobel_y.to(device=cue.device, dtype=cue.dtype)
        laplace = self.laplace.to(device=cue.device, dtype=cue.dtype)
        gx = F.conv2d(cue, sobel_x, padding=1)
        gy = F.conv2d(cue, sobel_y, padding=1)
        lap = F.conv2d(cue, laplace, padding=1)
        return gx, gy, lap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] < 3:
            raise ValueError("MiliotoBonnetAgri requires at least RGB-like first three channels.")

        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]

        # RGB vegetation indices used in the crop/weed literature.
        exg = 2.0 * g - r - b
        exr = 1.4 * r - g
        cive = 0.441 * r - 0.811 * g + 0.385 * b
        ndi = self._safe_div(g - r, g + r + _EPS)

        # Differentiable HSV-like supporting cues without hard OpenCV dependency.
        rgb = torch.cat([r, g, b], dim=1)
        max_rgb = torch.amax(rgb, dim=1, keepdim=True)
        min_rgb = torch.amin(rgb, dim=1, keepdim=True)
        value = max_rgb
        chroma = max_rgb - min_rgb
        saturation = self._safe_div(chroma, max_rgb + _EPS)
        green_dominance = self._safe_div(g, r + g + b + _EPS)

        gx, gy, lap = self._edge_maps(exg)

        cues: list[torch.Tensor] = [
            x,
            exg,
            exr,
            cive,
            ndi,
            value,
            saturation,
            green_dominance,
            gx,
            gy,
            lap,
        ]

        if x.shape[1] >= 5 and self.use_multispectral_indices:
            # Convention used in this repo: RGB + red-edge + NIR for WeedsGalore.
            red_edge = x[:, 3:4]
            nir = x[:, 4:5]
            ndvi = self._safe_div(nir - r, nir + r + _EPS)
            ndre = self._safe_div(nir - red_edge, nir + red_edge + _EPS)
            cues.extend([ndvi, ndre])

        return torch.cat(cues, dim=1)


class EncoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, depth: int, dropout: float) -> None:
        super().__init__()
        self.proj = ConvGNReLU(in_channels, out_channels, kernel_size=3)
        self.blocks = nn.Sequential(
            *[
                ResidualSeparableBottleneck(
                    out_channels,
                    reduction=2,
                    dilation=1 if i % 2 == 0 else 2,
                    dropout=dropout,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.proj(x))


class DecoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, depth: int, dropout: float) -> None:
        super().__init__()
        self.proj = ConvGNReLU(in_channels, out_channels, kernel_size=3)
        self.blocks = nn.Sequential(
            *[
                ResidualSeparableBottleneck(
                    out_channels,
                    reduction=2,
                    dilation=1,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.proj(x))


class MiliotoBonnetAgri(nn.Module):
    """Milioto/Bonnet-style efficient crop-weed segmentation network.

    It combines paper-style background-knowledge input cues with a compact
    SegNet/ENet-inspired encoder-decoder using residual separable bottlenecks
    and max-unpooling with encoder pooling indices.
    """

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 5,
        channels: Iterable[int] = (32, 48, 64, 96),
        encoder_depths: Iterable[int] = (1, 2, 2, 2),
        decoder_depths: Iterable[int] = (1, 1, 1),
        dropout: float = 0.05,
        use_background_cues: bool = True,
        use_multispectral_indices: bool = True,
    ) -> None:
        super().__init__()
        channels = tuple(int(c) for c in channels)
        encoder_depths = tuple(int(d) for d in encoder_depths)
        decoder_depths = tuple(int(d) for d in decoder_depths)
        if len(channels) != 4:
            raise ValueError("channels must contain exactly four values, e.g. (32,48,64,96).")
        if len(encoder_depths) != 4:
            raise ValueError("encoder_depths must contain exactly four values.")
        if len(decoder_depths) != 3:
            raise ValueError("decoder_depths must contain exactly three values.")

        self.num_classes = int(num_classes)
        self.input_channels = int(input_channels)
        self.use_background_cues = bool(use_background_cues)

        if self.use_background_cues:
            self.cues = BackgroundKnowledgeStem(
                input_channels=input_channels,
                use_multispectral_indices=use_multispectral_indices,
            )
            in_ch = self.cues.out_channels
        else:
            self.cues = nn.Identity()
            in_ch = input_channels

        c1, c2, c3, c4 = channels
        self.stem = ConvGNReLU(in_ch, c1, kernel_size=3)

        self.enc1 = EncoderStage(c1, c1, depth=encoder_depths[0], dropout=dropout)
        self.enc2 = EncoderStage(c1, c2, depth=encoder_depths[1], dropout=dropout)
        self.enc3 = EncoderStage(c2, c3, depth=encoder_depths[2], dropout=dropout)
        self.bottleneck = EncoderStage(c3, c4, depth=encoder_depths[3], dropout=dropout)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)
        self.unpool = nn.MaxUnpool2d(kernel_size=2, stride=2)

        # MaxUnpool2d requires the channel count to match the saved pooling indices.
        # Reduce before unpooling, then refine after spatial restoration.
        self.up3_reduce = ConvGNReLU(c4, c3, kernel_size=1)
        self.up2_reduce = ConvGNReLU(c3, c2, kernel_size=1)
        self.up1_reduce = ConvGNReLU(c2, c1, kernel_size=1)

        self.dec3 = DecoderStage(c3, c3, depth=decoder_depths[0], dropout=dropout)
        self.dec2 = DecoderStage(c2, c2, depth=decoder_depths[1], dropout=dropout)
        self.dec1 = DecoderStage(c1, c1, depth=decoder_depths[2], dropout=dropout)
        self.refine = nn.Sequential(
            SeparableConvGNReLU(c1, c1, kernel_size=3),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.GroupNorm, nn.BatchNorm2d)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]

        x = self.cues(x)
        x = self.stem(x)

        e1 = self.enc1(x)
        p1, idx1 = self.pool(e1)
        size1 = e1.shape

        e2 = self.enc2(p1)
        p2, idx2 = self.pool(e2)
        size2 = e2.shape

        e3 = self.enc3(p2)
        p3, idx3 = self.pool(e3)
        size3 = e3.shape

        b = self.bottleneck(p3)

        y = self.up3_reduce(b)
        y = self.unpool(y, idx3, output_size=size3)
        y = self.dec3(y)
        y = y + e3

        y = self.up2_reduce(y)
        y = self.unpool(y, idx2, output_size=size2)
        y = self.dec2(y)
        y = y + e2

        y = self.up1_reduce(y)
        y = self.unpool(y, idx1, output_size=size1)
        y = self.dec1(y)
        y = y + e1

        logits = self.head(self.refine(y))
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
    return MiliotoBonnetAgri(num_classes=num_classes, input_channels=input_channels, **kwargs)
