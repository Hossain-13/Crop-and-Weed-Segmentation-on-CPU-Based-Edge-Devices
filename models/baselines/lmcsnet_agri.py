"""LMCSNet-Agri: Lightweight Multispectral Crop-Weed Segmentation adaptation.

Paper-reconstructed from "Lightweight Multispectral Crop-Weed Segmentation for
Precision Agriculture" (arXiv:2505.07444). The paper describes a lightweight
Transformer-CNN hybrid for WeedsGalore that processes RGB, NIR, and Red-Edge
through specialized encoders, refines each modality with Transformer blocks,
uses dynamic/gated modality fusion, then decodes with pyramid/context fusion.

Adaptations:
- input expected as RGB + Red-Edge + NIR by default: [R, G, B, RE, NIR]
- 3-class raw logits for background/crop/weed
- pure PyTorch, no external transformer library
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int, preferred: int = 8) -> int:
    for g in range(min(preferred, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int | None = None, groups: int = 1):
        super().__init__()
        if p is None:
            p = k // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, groups=groups, bias=False),
            nn.GroupNorm(_group_count(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            ConvGNAct(in_ch, in_ch, k=3, s=stride, groups=in_ch),
            ConvGNAct(in_ch, out_ch, k=1, p=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        attn, _ = self.attn(y, y, y, need_weights=False)
        x = x + attn
        x = x + self.ffn(self.norm2(x))
        return x


class ModalityEncoder(nn.Module):
    def __init__(self, in_ch: int, channels: Sequence[int]):
        super().__init__()
        c1, c2, c3 = [int(v) for v in channels]
        self.stem = nn.Sequential(ConvGNAct(in_ch, c1), DepthwiseSeparableConv(c1, c1))
        self.down1 = DepthwiseSeparableConv(c1, c2, stride=2)
        self.down2 = DepthwiseSeparableConv(c2, c3, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.stem(x)     # H
        f2 = self.down1(f1)   # H/2
        f3 = self.down2(f2)   # H/4
        return f1, f2, f3


class ModalityTransformerRefiner(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int, depth: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.proj = ConvGNAct(in_ch, embed_dim, k=1, p=0)
        self.blocks = nn.ModuleList([TinyTransformerBlock(embed_dim, heads, mlp_ratio, dropout) for _ in range(depth)])
        self.out = ConvGNAct(embed_dim, embed_dim, k=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens)
        y = tokens.transpose(1, 2).reshape(b, c, h, w)
        return self.out(y)


class DynamicGatedFusion(nn.Module):
    """Softmax modality weighting from global pooled descriptors."""

    def __init__(self, channels: int, modalities: int = 3, reduction: int = 4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.modalities = modalities
        self.score = nn.Sequential(
            nn.Linear(channels * modalities, hidden),
            nn.GELU(),
            nn.Linear(hidden, modalities),
        )
        self.refine = ConvGNAct(channels, channels, k=3)

    def forward(self, features: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if len(features) != self.modalities:
            raise ValueError(f"Expected {self.modalities} modality features, got {len(features)}")
        pooled = [F.adaptive_avg_pool2d(f, 1).flatten(1) for f in features]
        weights = torch.softmax(self.score(torch.cat(pooled, dim=1)), dim=1)
        fused = 0.0
        for i, f in enumerate(features):
            fused = fused + weights[:, i].view(-1, 1, 1, 1) * f
        return self.refine(fused), weights


class PyramidPooling(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool_sizes: Sequence[int] = (1, 2, 4)):
        super().__init__()
        inter = max(8, in_ch // 4)
        self.paths = nn.ModuleList([ConvGNAct(in_ch, inter, k=1, p=0) for _ in pool_sizes])
        self.pool_sizes = tuple(pool_sizes)
        self.fuse = ConvGNAct(in_ch + inter * len(pool_sizes), out_ch, k=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        outs = [x]
        for pool_size, path in zip(self.pool_sizes, self.paths):
            pooled = F.adaptive_avg_pool2d(x, (pool_size, pool_size))
            outs.append(F.interpolate(path(pooled), size=size, mode="bilinear", align_corners=False))
        return self.fuse(torch.cat(outs, dim=1))


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.skip_proj = ConvGNAct(skip_ch, out_ch, k=1, p=0)
        self.fuse = nn.Sequential(
            ConvGNAct(in_ch + out_ch, out_ch, k=1, p=0),
            DepthwiseSeparableConv(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        skip = self.skip_proj(skip)
        return self.fuse(torch.cat([x, skip], dim=1))


class LMCSNetAgri(nn.Module):
    def __init__(
        self,
        num_classes: int,
        input_channels: int = 5,
        modality_channels: Sequence[int] = (32, 64, 128),
        embed_dim: int = 128,
        transformer_depth: int = 1,
        transformer_heads: int = 4,
        mlp_ratio: float = 2.0,
        decoder_channels: int = 96,
        dropout: float = 0.05,
        use_modality_dropout: bool = False,
    ):
        super().__init__()
        if input_channels < 5:
            # RGB-only fallback for smoke tests or non-multispectral datasets.
            self.rgb_slice = slice(0, min(3, input_channels))
            self.has_re_nir = False
        else:
            self.rgb_slice = slice(0, 3)
            self.has_re_nir = True
        c1, c2, c3 = [int(v) for v in modality_channels]
        self.use_modality_dropout = bool(use_modality_dropout)

        self.rgb_encoder = ModalityEncoder(3, (c1, c2, c3))
        self.re_encoder = ModalityEncoder(1, (max(8, c1 // 2), max(16, c2 // 2), c3))
        self.nir_encoder = ModalityEncoder(1, (max(8, c1 // 2), max(16, c2 // 2), c3))

        self.rgb_refiner = ModalityTransformerRefiner(c3, embed_dim, transformer_depth, transformer_heads, mlp_ratio, dropout)
        self.re_refiner = ModalityTransformerRefiner(c3, embed_dim, transformer_depth, transformer_heads, mlp_ratio, dropout)
        self.nir_refiner = ModalityTransformerRefiner(c3, embed_dim, transformer_depth, transformer_heads, mlp_ratio, dropout)
        self.fusion = DynamicGatedFusion(embed_dim, modalities=3)
        self.ppm = PyramidPooling(embed_dim, decoder_channels)

        # Skip fusion uses RGB high-res texture plus lightweight spectral projections.
        self.skip2_proj = ConvGNAct(c2 + max(16, c2 // 2) * 2, decoder_channels, k=1, p=0)
        self.skip1_proj = ConvGNAct(c1 + max(8, c1 // 2) * 2, decoder_channels // 2, k=1, p=0)
        self.dec2 = DecoderBlock(decoder_channels, decoder_channels, decoder_channels)
        self.dec1 = DecoderBlock(decoder_channels, decoder_channels // 2, decoder_channels // 2)
        self.refine = nn.Sequential(
            DepthwiseSeparableConv(decoder_channels // 2, decoder_channels // 2),
            nn.Dropout2d(dropout),
            nn.Conv2d(decoder_channels // 2, num_classes, kernel_size=1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _split_modalities(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        if c >= 5:
            rgb = x[:, 0:3]
            re = x[:, 3:4]
            nir = x[:, 4:5]
        elif c == 3:
            rgb = x
            # RGB fallback: use green-dominance proxies when RE/NIR are unavailable.
            re = x[:, 1:2]
            nir = x[:, 1:2]
        else:
            # Pad low-channel inputs to RGB-like shape for robustness.
            pad = x.mean(dim=1, keepdim=True)
            rgb = torch.cat([x, pad.repeat(1, max(0, 3 - c), 1, 1)], dim=1)[:, :3]
            re = pad
            nir = pad
        return rgb, re, nir

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        rgb, re, nir = self._split_modalities(x)
        rgb1, rgb2, rgb3 = self.rgb_encoder(rgb)
        re1, re2, re3 = self.re_encoder(re)
        nir1, nir2, nir3 = self.nir_encoder(nir)

        rgb_t = self.rgb_refiner(rgb3)
        re_t = self.re_refiner(re3)
        nir_t = self.nir_refiner(nir3)

        if self.training and self.use_modality_dropout:
            # Keep RGB always; randomly weaken one spectral modality for robustness.
            if torch.rand((), device=x.device) < 0.25:
                re_t = re_t * 0.0
            if torch.rand((), device=x.device) < 0.25:
                nir_t = nir_t * 0.0

        fused, _weights = self.fusion([rgb_t, re_t, nir_t])
        y = self.ppm(fused)

        skip2 = self.skip2_proj(torch.cat([rgb2, re2, nir2], dim=1))
        skip1 = self.skip1_proj(torch.cat([rgb1, re1, nir1], dim=1))
        y = self.dec2(y, skip2)
        y = self.dec1(y, skip1)
        logits = self.refine(y)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


def build_model(num_classes: int, input_channels: int = 5, pretrained: bool = False, **kwargs) -> nn.Module:
    _ = pretrained
    return LMCSNetAgri(num_classes=num_classes, input_channels=input_channels, **kwargs)
