"""HCTNet-Agri: paper-reconstructed hybrid CNN-transformer crop/weed segmentation network.

This file implements a clean PyTorch adaptation of the Crop Protection 2025 paper:
"A hybrid CNN-transformer network: Accurate and efficient semantic segmentation
of crops and weeds on resource-constrained embedded devices".

The paper describes an encoder-decoder network using CEDB, PITSEM, G-L SFB,
and FEB modules. This implementation keeps those module names and behavior
close to the paper description while adapting the network to this thesis repo:
- configurable 3- or 5-channel input,
- configurable number of output classes,
- raw logits output for CrossEntropy/Dice losses,
- no sigmoid/softmax inside the model,
- no custom CUDA dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int, preferred: int = 8) -> int:
    """Return a GroupNorm group count that divides channels."""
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
        groups: int = 1,
        dilation: int = 1,
        act: bool = True,
    ):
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
            nn.BatchNorm2d(out_channels),
        ]
        if act:
            layers.append(nn.GELU())
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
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


class CEDB(nn.Module):
    """Concat Extended Downsampling Block.

    Paper-aligned intent:
    - downsample efficiently,
    - preserve local spatial information,
    - reduce memory-access-heavy wide convolution use.

    Implementation:
    branch A: depthwise-separable stride-2 convolution
    branch B: average-pooling input injection + 1x1 projection
    concat -> 1x1 fuse -> depthwise refinement
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        conv_channels = out_channels // 2
        pool_channels = out_channels - conv_channels

        self.conv_branch = DepthwiseSeparableConv(
            in_channels,
            conv_channels,
            kernel_size=3,
            stride=2,
        )
        self.pool_branch = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1),
            ConvGNAct(in_channels, pool_channels, kernel_size=1),
        )
        self.fuse = nn.Sequential(
            ConvGNAct(out_channels, out_channels, kernel_size=1),
            DepthwiseSeparableConv(out_channels, out_channels, kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.conv_branch(x), self.pool_branch(x)], dim=1)
        return self.fuse(y)


class SharedTransformerBlock(nn.Module):
    """Small shared transformer block used inside PITSEM.

    It is used only on H/16 features and uses spatially reduced K/V tokens. This
    keeps the transformer branch practical on CPU/Pi while retaining the paper
    idea of a shared global semantic transformer.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.05,
        sr_ratio: int = 2,
    ):
        super().__init__()
        hidden = int(round(dim * mlp_ratio))
        self.dim = int(dim)
        self.sr_ratio = max(1, int(sr_ratio))
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def _reduce_kv(self, tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
        if self.sr_ratio <= 1 or h < self.sr_ratio or w < self.sr_ratio:
            return tokens
        b, n, c = tokens.shape
        feature = tokens.transpose(1, 2).reshape(b, c, h, w)
        reduced = F.avg_pool2d(feature, kernel_size=self.sr_ratio, stride=self.sr_ratio)
        return reduced.flatten(2).transpose(1, 2)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        q = self.norm1(x)
        kv = self.norm_kv(self._reduce_kv(q, h, w))
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class PITSEM(nn.Module):
    """Parallel Input Transformer Semantic Enhancement Module.

    Multi-scale encoder features are projected to a common embedding width,
    resized to the H/16 resolution, enhanced by the same shared transformer
    block, and fused into one global semantic map.
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        embed_dim: int = 64,
        num_heads: int = 2,
        depth: int = 1,
        mlp_ratio: float = 2.0,
        dropout: float = 0.05,
        target_index: int = 3,
        sr_ratio: int = 2,
    ):
        super().__init__()
        self.target_index = int(target_index)
        self.projections = nn.ModuleList(
            [ConvGNAct(ch, embed_dim, kernel_size=1) for ch in in_channels]
        )
        self.shared_blocks = nn.Sequential(
            *[
                SharedTransformerBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    sr_ratio=sr_ratio,
                )
                for _ in range(depth)
            ]
        )
        self.fuse = nn.Sequential(
            ConvGNAct(embed_dim * len(in_channels), embed_dim, kernel_size=1),
            DepthwiseSeparableConv(embed_dim, embed_dim, kernel_size=3),
        )

    def _enhance_one(self, feature: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feature.shape
        tokens = feature.flatten(2).transpose(1, 2)  # B, HW, C
        for block in self.shared_blocks:
            tokens = block(tokens, h, w)
        return tokens.transpose(1, 2).reshape(b, c, h, w)

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(features) != len(self.projections):
            raise ValueError(f"Expected {len(self.projections)} features, got {len(features)}")
        target_size = features[self.target_index].shape[-2:]
        enhanced: list[torch.Tensor] = []
        for feature, projection in zip(features, self.projections):
            projected = projection(feature)
            if projected.shape[-2:] != target_size:
                projected = F.interpolate(
                    projected,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            enhanced.append(self._enhance_one(projected))
        return self.fuse(torch.cat(enhanced, dim=1))


class GLSFB(nn.Module):
    """Global-Local Semantic Fusion Block.

    Fuses a local encoder skip with PITSEM global semantics, using a small gate
    to control how much global context is injected into the local path.
    """

    def __init__(self, local_channels: int, global_channels: int, out_channels: int):
        super().__init__()
        self.local_proj = ConvGNAct(local_channels, out_channels, kernel_size=1)
        self.global_proj = ConvGNAct(global_channels, out_channels, kernel_size=1)
        self.fuse = ConvGNAct(out_channels * 2, out_channels, kernel_size=1)
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, local: torch.Tensor, global_feature: torch.Tensor) -> torch.Tensor:
        local_p = self.local_proj(local)
        global_p = self.global_proj(global_feature)
        if global_p.shape[-2:] != local_p.shape[-2:]:
            global_p = F.interpolate(
                global_p,
                size=local_p.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        fused = self.fuse(torch.cat([local_p, global_p], dim=1))
        gate = self.gate(fused)
        return local_p + gate * fused


class FEB(nn.Module):
    """Fusion Enhancement Block used by the decoder."""

    def __init__(
        self,
        decoder_channels: int,
        skip_channels: int,
        global_channels: int,
        out_channels: int,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.decoder_proj = ConvGNAct(decoder_channels, out_channels, kernel_size=1)
        self.skip_fusion = GLSFB(skip_channels, global_channels, out_channels)
        self.refine = nn.Sequential(
            ConvGNAct(out_channels * 2, out_channels, kernel_size=1),
            DepthwiseSeparableConv(out_channels, out_channels, kernel_size=3),
            nn.Dropout2d(dropout),
            DepthwiseSeparableConv(out_channels, out_channels, kernel_size=3),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        global_feature: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        dec = self.decoder_proj(x)
        skip_enhanced = self.skip_fusion(skip, global_feature)
        refined = self.refine(torch.cat([dec, skip_enhanced], dim=1))
        return dec + self.res_scale * refined


@dataclass(frozen=True)
class HCTNetConfig:
    channels: tuple[int, int, int, int, int] = (16, 24, 32, 48, 64)
    embed_dim: int = 64
    decoder_channels: int = 48
    transformer_heads: int = 2
    transformer_depth: int = 1
    mlp_ratio: float = 2.0
    dropout: float = 0.05
    sr_ratio: int = 2


class HCTNetAgri(nn.Module):
    """Hybrid CNN-Transformer Network adapted for crop/weed segmentation."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 5,
        channels: Sequence[int] = (16, 24, 32, 48, 64),
        embed_dim: int = 64,
        decoder_channels: int = 48,
        transformer_heads: int = 2,
        transformer_depth: int = 1,
        mlp_ratio: float = 2.0,
        dropout: float = 0.05,
        sr_ratio: int = 2,
    ):
        super().__init__()
        if len(channels) != 5:
            raise ValueError("HCTNetAgri expects exactly five channel stages.")
        c1, c2, c3, c4, c5 = [int(ch) for ch in channels]
        embed_dim = int(embed_dim)
        decoder_channels = int(decoder_channels)

        self.stem = nn.Sequential(
            ConvGNAct(input_channels, c1, kernel_size=3),
            DepthwiseSeparableConv(c1, c1, kernel_size=3),
        )

        self.cedb1 = CEDB(c1, c1)  # H/2
        self.cedb2 = CEDB(c1, c2)  # H/4
        self.cedb3 = CEDB(c2, c3)  # H/8
        self.cedb4 = CEDB(c3, c4)  # H/16
        self.cedb5 = CEDB(c4, c5)  # H/32

        # PITSEM target_index=3 means all features are resized to f4, i.e. H/16.
        self.pitsem = PITSEM(
            in_channels=(c1, c2, c3, c4, c5),
            embed_dim=embed_dim,
            num_heads=transformer_heads,
            depth=transformer_depth,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            target_index=3,
            sr_ratio=sr_ratio,
        )

        self.context_refine = nn.Sequential(
            DepthwiseSeparableConv(embed_dim, embed_dim, kernel_size=3),
            ConvGNAct(embed_dim, decoder_channels, kernel_size=1),
        )

        self.dec4 = FEB(decoder_channels, c4, embed_dim, decoder_channels, dropout=dropout)
        self.dec3 = FEB(decoder_channels, c3, embed_dim, decoder_channels, dropout=dropout)
        self.dec2 = FEB(decoder_channels, c2, embed_dim, decoder_channels, dropout=dropout)
        self.dec1 = FEB(decoder_channels, c1, embed_dim, decoder_channels, dropout=dropout)

        self.head = nn.Sequential(
            DepthwiseSeparableConv(decoder_channels, decoder_channels, kernel_size=3),
            nn.Dropout2d(dropout),
            nn.Conv2d(decoder_channels, num_classes, kernel_size=1),
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]

        stem = self.stem(x)
        f1 = self.cedb1(stem)  # H/2
        f2 = self.cedb2(f1)    # H/4
        f3 = self.cedb3(f2)    # H/8
        f4 = self.cedb4(f3)    # H/16
        f5 = self.cedb5(f4)    # H/32

        global_feature = self.pitsem([f1, f2, f3, f4, f5])
        y = self.context_refine(global_feature)

        y = self.dec4(y, f4, global_feature)
        y = self.dec3(y, f3, global_feature)
        y = self.dec2(y, f2, global_feature)
        y = self.dec1(y, f1, global_feature)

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
    _ = pretrained  # This paper-reconstructed model has no pretrained weights.
    return HCTNetAgri(
        num_classes=num_classes,
        input_channels=input_channels,
        **kwargs,
    )
