"""Proposed Tradeoff Fusion Net for 5-channel crop/weed segmentation.

Original thesis model idea:
- Frontiers Attention-Lite: narrow channels, split dilated RDC blocks,
  cheap spatial/channel attention, additive skip fusion.
- PIDNet-S: H/4 detail branch, low-resolution context branch,
  boundary branch, final upsample.
- Mamba-like baselines: high accuracy from long-range context, but too slow
  if used heavily. Therefore MambaLite context is used only at H/16 and/or H/32.

This updated file keeps the earlier A/B/C ablations and adds two 256-focused
Frontiers/U-Net-style refinement variants:

    variant="a_nomamba"       -> Frontiers/PID fusion only
    variant="b_h32mamba"     -> adds tiny MambaLite at H/32 only
    variant="c_h16h32mamba"  -> adds MambaLite at H/16 and H/32
    variant="d_h2refine"             -> C + cheap H/2 U-Net-like refinement skip
    variant="e_h2h1refine"           -> D + full-res stem refinement accuracy push
    variant="f_h2lite_refine"        -> D idea, but STDC/PID-style cheap H/2 refine/head
    variant="g_dualfast_h2refine"    -> D idea with DDRNet-style bilateral H/2<->H/4 fusion
    variant="h_h1micro_refine"       -> E idea with tiny full-res residual correction head
    variant="i_h2refine_nomamba"     -> D-style refinement without H/16-H/32 Mamba context
    variant="j_h1micro_nomamba"       -> H architecture, but no H/16 or H/32 Mamba
    variant="k_h1micro_h32mamba"      -> H architecture, but Mamba only at H/32
    variant="l_h1micro_h16mamba"      -> H architecture, but Mamba only at H/16

Use D/E as the proven references. F/G/H/I are the next realtime-inspired
proposals: they keep the D/E detail-refinement lesson, but borrow fast skip
fusion, dual-resolution exchange, ReLU-based cheap blocks, and micro heads from
STDC/DDRNet/PP-LiteSeg/BiSeNetV2-style baselines.

Interface:
- build_model(num_classes=3, input_channels=5, pretrained=False, **kwargs)
- returns raw logits [B, num_classes, H, W]
- pure PyTorch; no custom CUDA or mamba-ssm dependency
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        s: int = 1,
        p: int | None = None,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        if p is None:
            p = k // 2
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.SiLU(inplace=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DSConv(nn.Module):
    """Depthwise-separable conv: main speed primitive."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1, act: bool = True) -> None:
        super().__init__()
        padding = dilation
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_ch,
                bias=False,
            ),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.SiLU(inplace=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DSResidualBlock(nn.Module):
    def __init__(self, channels: int, expansion: float = 1.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = max(channels, int(round(channels * expansion)))
        self.block = nn.Sequential(
            ConvBNAct(channels, hidden, k=1),
            DSConv(hidden, hidden),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            ConvBNAct(hidden, channels, k=1, act=False),
        )
        self.act = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class RDCBlock(nn.Module):
    """Frontiers-style split dilated residual context block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dilations: Sequence[int] = (1, 2, 5, 8),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pre = ConvBNAct(in_ch, out_ch, k=1)
        self.dilations = tuple(dilations)

        n = len(self.dilations)
        base = out_ch // n
        sizes = [base] * n
        sizes[-1] += out_ch - sum(sizes)
        self.split_sizes = sizes

        self.branches = nn.ModuleList([DSConv(ch, ch, dilation=d) for ch, d in zip(sizes, self.dilations)])
        self.fuse = nn.Sequential(
            ConvBNAct(out_ch, out_ch, k=1),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.shortcut = ConvBNAct(in_ch, out_ch, k=1, act=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pre(x)
        chunks = torch.split(y, self.split_sizes, dim=1)
        y = torch.cat([branch(chunk) for branch, chunk in zip(self.branches, chunks)], dim=1)
        y = self.fuse(y)
        return self.act(y + self.shortcut(x))


class TinyPAPPM(nn.Module):
    """Tiny PIDNet/PAPPM-style context pooling for low-resolution features."""

    def __init__(self, channels: int, branch_ch: int | None = None) -> None:
        super().__init__()
        if branch_ch is None:
            branch_ch = max(8, channels // 4)
        self.local = ConvBNAct(channels, branch_ch, k=1)
        self.pool2 = ConvBNAct(channels, branch_ch, k=1)
        self.pool4 = ConvBNAct(channels, branch_ch, k=1)
        self.pool8 = ConvBNAct(channels, branch_ch, k=1)
        self.global_pool = nn.Sequential(
            nn.Conv2d(channels, branch_ch, kernel_size=1, bias=True),
            nn.SiLU(inplace=False),
        )
        self.fuse = ConvBNAct(branch_ch * 5, channels, k=1)

    def _pooled(self, x: torch.Tensor, size: int, conv: nn.Module) -> torch.Tensor:
        h, w = x.shape[-2:]
        y = F.adaptive_avg_pool2d(x, output_size=(min(size, h), min(size, w)))
        y = conv(y)
        return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        g = F.adaptive_avg_pool2d(x, output_size=1)
        g = self.global_pool(g)
        g = F.interpolate(g, size=(h, w), mode="bilinear", align_corners=False)
        y = torch.cat(
            [
                self.local(x),
                self._pooled(x, 2, self.pool2),
                self._pooled(x, 4, self.pool4),
                self._pooled(x, 8, self.pool8),
                g,
            ],
            dim=1,
        )
        return self.fuse(y) + x


class SpatialChannelGate(nn.Module):
    """Cheap Frontiers-style fusion gate."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=False),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_gate(x)
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        sp = self.spatial_gate(torch.cat([avg, mx], dim=1))
        return x * sp


class MambaLiteDirectionalContext(nn.Module):
    """CPU-safe Mamba-like directional context mixer.

    It summarizes horizontal and vertical scan directions with depthwise 1D
    token mixers, then applies a gated residual update. Use only at H/16 or H/32.
    """

    def __init__(self, channels: int, kernel_size: int = 7, expansion: float = 1.0) -> None:
        super().__init__()
        hidden = max(channels, int(round(channels * expansion)))
        pad = kernel_size // 2
        self.norm = nn.BatchNorm2d(channels)
        self.in_proj = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=False)
        self.h_mixer = nn.Conv1d(hidden, hidden, kernel_size=kernel_size, padding=pad, groups=hidden, bias=False)
        self.v_mixer = nn.Conv1d(hidden, hidden, kernel_size=kernel_size, padding=pad, groups=hidden, bias=False)
        self.out_proj = nn.Sequential(
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        y, gate = self.in_proj(self.norm(x)).chunk(2, dim=1)
        y = self.act(y)
        gate = torch.sigmoid(gate)

        h_seq = y.mean(dim=2)  # B,C,W
        h_ctx = self.h_mixer(h_seq).unsqueeze(2).expand(-1, -1, h, -1)

        v_seq = y.mean(dim=3)  # B,C,H
        v_ctx = self.v_mixer(v_seq).unsqueeze(3).expand(-1, -1, -1, w)

        ctx = (h_ctx + v_ctx) * gate
        return x + self.out_proj(ctx)


class BoundaryBranch(nn.Module):
    def __init__(self, channels: int, depth: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*[DSResidualBlock(channels, dropout=dropout) for _ in range(depth)])
        self.edge_gate = nn.Sequential(
            ConvBNAct(channels, channels, k=3),
            nn.Conv2d(channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.edge_features = ConvBNAct(channels, channels, k=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.blocks(x)
        gate = self.edge_gate(feat)
        return self.edge_features(feat), gate


class FastSkipGate(nn.Module):
    """Realtime-inspired skip gate used by F/G/H.

    The original D/E gate combines channel squeeze-excitation and a 7x7 spatial
    mask. That is good for accuracy, but at H/2 or H/1 it is not free on CPU.
    This gate keeps the useful boundary/selectivity idea with a single local
    spatial mask, borrowing the cheap gating style used by BiSeNet/DDR-like
    realtime decoders.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mask = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.mask(x)


class FastRefineBlock(nn.Module):
    """Cheap ReLU depthwise residual block for high-resolution refinement.

    D/E use SiLU + 1x1 expand + depthwise + 1x1. For high-resolution H/2-H/1
    refinement, the realtime baselines show that branchless ReLU depthwise
    blocks are much cheaper. This block intentionally keeps capacity low and
    leaves accuracy recovery to skip/detail fusion instead of heavy full-res
    compute.
    """

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class STDCRefineBlock(nn.Module):
    """Small STDC-style local aggregation block for H/2 details.

    STDC-Seg was one of the strongest realtime idea baselines: faster than the
    proposed D/E variants, but below them in accuracy. This block borrows only
    its useful part for our model: short-term dense local aggregation inside the
    already-proven D-style refinement path.
    """

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        c1 = max(8, channels // 2)
        c2 = max(8, channels // 4)
        c3 = channels - c1 - c2
        if c3 < 8:
            c2 = max(8, channels - c1 - 8)
            c3 = channels - c1 - c2
        self.conv1 = ConvBNAct(channels, c1, k=1)
        self.conv2 = DSConv(c1, c2)
        self.conv3 = DSConv(c2, c3)
        self.project = ConvBNAct(c1 + c2 + c3, channels, k=1, act=False)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.conv1(x)
        y2 = self.conv2(y1)
        y3 = self.conv3(y2)
        y = self.project(torch.cat([y1, y2, y3], dim=1))
        return self.act(x + self.drop(y))


class FastSegHead(nn.Module):
    """Light segmentation head for realtime-refine variants."""

    def __init__(self, channels: int, num_classes: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(channels, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class DualFastH2Fusion(nn.Module):
    """DDRNet-style bilateral exchange between the H/2 skip and H/4 fused map.

    D uses one-way H/4 -> H/2 upsampling. DDRNet-Slim was much faster because
    it keeps a high-resolution branch and repeatedly exchanges information with
    a low-resolution context branch. This module adds one cheap exchange step
    only at the refinement point, so it improves the architecture without
    turning the proposed model into DDRNet.
    """

    def __init__(self, h2_channels: int, h4_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.h2_to_h4 = DSConv(h2_channels, h4_channels, stride=2, act=False)
        self.h4_to_h2 = ConvBNAct(h4_channels, h2_channels, k=1, act=False)
        self.h2_gate = FastSkipGate(h2_channels)
        self.h4_gate = FastSkipGate(h4_channels)
        self.refine = FastRefineBlock(h2_channels, dropout=dropout)

    def forward(self, h2_skip: torch.Tensor, h4_fused: torch.Tensor) -> torch.Tensor:
        # Low-resolution branch receives a detail hint, then returns context to H/2.
        h4 = h4_fused + self.h4_gate(self.h2_to_h4(h2_skip))
        h2_context = F.interpolate(self.h4_to_h2(h4), size=h2_skip.shape[-2:], mode="bilinear", align_corners=False)
        h2 = self.h2_gate(h2_skip) + h2_context
        return self.refine(h2)


class ProposedTradeoffFusionNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        input_channels: int = 5,
        variant: str = "b_h32mamba",
        stem_channels: Sequence[int] = (16, 32, 48),
        context_channels: Sequence[int] = (72, 104, 144),
        detail_depth: int = 2,
        boundary_depth: int = 2,
        context_depths: Sequence[int] = (1, 1, 1),
        h2_refine_depth: int = 1,
        h1_refine_depth: int = 1,
        mamba_kernel: int = 7,
        mamba_expansion: float = 1.0,
        dropout: float = 0.03,
    ) -> None:
        super().__init__()
        allowed = {
            "a_nomamba",
            "b_h32mamba",
            "c_h16h32mamba",
            "d_h2refine",
            "e_h2h1refine",
            "f_h2lite_refine",
            "g_dualfast_h2refine",
            "h_h1micro_refine",
            "i_h2refine_nomamba",
            "j_h1micro_nomamba",
            "k_h1micro_h32mamba",
            "l_h1micro_h16mamba",
        }
        if variant not in allowed:
            raise ValueError(f"Unknown variant: {variant}. Allowed: {sorted(allowed)}")
        self.variant = variant
        self.use_h2_refine = variant in {
            "d_h2refine",
            "e_h2h1refine",
            "f_h2lite_refine",
            "g_dualfast_h2refine",
            "h_h1micro_refine",
            "i_h2refine_nomamba",
            "j_h1micro_nomamba",
            "k_h1micro_h32mamba",
            "l_h1micro_h16mamba",
        }
        self.use_h1_refine = variant in {"e_h2h1refine", "h_h1micro_refine", "j_h1micro_nomamba", "k_h1micro_h32mamba", "l_h1micro_h16mamba"}
        self.use_fast_h2_refine = variant in {"f_h2lite_refine", "h_h1micro_refine", "j_h1micro_nomamba", "k_h1micro_h32mamba", "l_h1micro_h16mamba"}
        self.use_dualfast_h2_refine = variant == "g_dualfast_h2refine"
        self.use_micro_h1_refine = variant in {"h_h1micro_refine", "j_h1micro_nomamba", "k_h1micro_h32mamba", "l_h1micro_h16mamba"}
        self.use_h16_mamba = variant in {
            "c_h16h32mamba",
            "d_h2refine",
            "e_h2h1refine",
            "f_h2lite_refine",
            "g_dualfast_h2refine",
            "h_h1micro_refine",
            "l_h1micro_h16mamba",
        }
        self.use_h32_mamba = variant in {
            "b_h32mamba",
            "c_h16h32mamba",
            "d_h2refine",
            "e_h2h1refine",
            "f_h2lite_refine",
            "g_dualfast_h2refine",
            "h_h1micro_refine",
            "k_h1micro_h32mamba",
        }

        c0, c1, c2 = [int(c) for c in stem_channels]
        c8, c16, c32 = [int(c) for c in context_channels]

        # Frontiers-style narrow stem, but PID-style early H/4 operating point.
        self.stem_full = ConvBNAct(input_channels, c0, k=3, s=1)
        self.stem_h2 = DSConv(c0, c1, stride=2)
        self.stem_h4 = DSConv(c1, c2, stride=2)

        self.detail = nn.Sequential(*[DSResidualBlock(c2, dropout=dropout) for _ in range(detail_depth)])
        self.boundary = BoundaryBranch(c2, depth=boundary_depth, dropout=dropout)

        # Context branch: mostly low-resolution work.
        self.down_h8 = DSConv(c2, c8, stride=2)
        self.ctx_h8 = nn.Sequential(*[RDCBlock(c8, c8, dropout=dropout) for _ in range(int(context_depths[0]))])
        self.down_h16 = DSConv(c8, c16, stride=2)
        self.ctx_h16 = nn.Sequential(*[RDCBlock(c16, c16, dropout=dropout) for _ in range(int(context_depths[1]))])
        self.mamba_h16 = (
            MambaLiteDirectionalContext(c16, kernel_size=mamba_kernel, expansion=mamba_expansion)
            if self.use_h16_mamba
            else nn.Identity()
        )
        self.down_h32 = DSConv(c16, c32, stride=2)
        self.ctx_h32 = nn.Sequential(*[RDCBlock(c32, c32, dropout=dropout) for _ in range(int(context_depths[2]))])
        self.pappm = TinyPAPPM(c32)
        self.mamba_h32 = (
            MambaLiteDirectionalContext(c32, kernel_size=mamba_kernel, expansion=mamba_expansion)
            if self.use_h32_mamba
            else nn.Identity()
        )

        # Additive, cheap top-down fusion.
        self.h32_to_h16 = ConvBNAct(c32, c16, k=1)
        self.h16_to_h4 = ConvBNAct(c16, c2, k=1)
        self.h8_to_h4 = ConvBNAct(c8, c2, k=1)

        self.detail_gate = SpatialChannelGate(c2)
        self.context_gate = SpatialChannelGate(c2)
        self.fuse = nn.Sequential(
            DSResidualBlock(c2, dropout=dropout),
            DSResidualBlock(c2, dropout=dropout),
        )

        # Original A/B/C head at H/4.
        self.head = nn.Sequential(
            DSConv(c2, c2),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(c2, num_classes, kernel_size=1),
        )

        # D/E/F/G/H/I: 256-focused refinement.
        # D/E are the proven versions. F/G/H/I keep the same high-level lesson
        # but replace high-resolution compute with realtime-inspired modules.
        if self.use_h2_refine:
            if self.use_dualfast_h2_refine:
                self.h2_dual_fusion = DualFastH2Fusion(c1, c2, dropout=dropout)
            else:
                self.h4_to_h2 = ConvBNAct(c2, c1, k=1)
                self.h2_skip_gate = FastSkipGate(c1) if self.use_fast_h2_refine else SpatialChannelGate(c1)
                if self.use_fast_h2_refine:
                    # F/H should be genuinely faster than D/E at the refinement point:
                    # one cheap ReLU depthwise block, no STDC chain unless a future config
                    # intentionally increases h2_refine_depth.
                    self.h2_refine = nn.Sequential(
                        *[FastRefineBlock(c1, dropout=dropout) for _ in range(max(1, int(h2_refine_depth)))]
                    )
                else:
                    self.h2_refine = nn.Sequential(*[DSResidualBlock(c1, dropout=dropout) for _ in range(int(h2_refine_depth))])

            if variant == "f_h2lite_refine":
                self.h2_head = nn.Conv2d(c1, num_classes, kernel_size=1)
            elif variant in {"g_dualfast_h2refine", "h_h1micro_refine", "j_h1micro_nomamba", "k_h1micro_h32mamba", "l_h1micro_h16mamba"}:
                self.h2_head = FastSegHead(c1, num_classes, dropout=dropout)
            else:
                self.h2_head = nn.Sequential(
                    DSConv(c1, c1),
                    nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
                    nn.Conv2d(c1, num_classes, kernel_size=1),
                )

        # E/H: full-resolution refinement. E is the original accuracy push. H is
        # the realtime-inspired micro-correction version meant to recover most
        # of E's boundary gain at lower CPU cost.
        if self.use_h1_refine:
            self.h2_to_h1 = ConvBNAct(c1, c0, k=1)
            self.h1_skip_gate = FastSkipGate(c0) if self.use_micro_h1_refine else SpatialChannelGate(c0)
            if self.use_micro_h1_refine:
                self.h1_refine = nn.Sequential(
                    FastRefineBlock(c0, dropout=dropout),
                    *[FastRefineBlock(c0, dropout=dropout) for _ in range(max(0, int(h1_refine_depth) - 1))],
                )
                self.h1_head = nn.Conv2d(c0, num_classes, kernel_size=1)
            else:
                self.h1_refine = nn.Sequential(*[DSResidualBlock(c0, dropout=dropout) for _ in range(int(h1_refine_depth))])
                self.h1_head = nn.Sequential(
                    DSConv(c0, c0),
                    nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
                    nn.Conv2d(c0, num_classes, kernel_size=1),
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]

        x0 = self.stem_full(x)    # H
        x1 = self.stem_h2(x0)     # H/2
        x4 = self.stem_h4(x1)     # H/4

        detail = self.detail(x4)
        edge_feat, edge_gate = self.boundary(x4)

        h8 = self.ctx_h8(self.down_h8(x4))
        h16 = self.ctx_h16(self.down_h16(h8))
        h16 = self.mamba_h16(h16)
        h32 = self.ctx_h32(self.down_h32(h16))
        h32 = self.pappm(h32)
        h32 = self.mamba_h32(h32)

        up16 = F.interpolate(self.h32_to_h16(h32), size=h16.shape[-2:], mode="bilinear", align_corners=False) + h16
        up4_from16 = F.interpolate(self.h16_to_h4(up16), size=x4.shape[-2:], mode="bilinear", align_corners=False)
        up4_from8 = F.interpolate(self.h8_to_h4(h8), size=x4.shape[-2:], mode="bilinear", align_corners=False)
        context = up4_from16 + up4_from8

        # Boundary-guided fusion: use edge gate to amplify context near detail boundaries.
        detail = self.detail_gate(detail + edge_feat)
        context = self.context_gate(context)
        fused = detail + context * (1.0 + edge_gate) + edge_feat * edge_gate
        fused = self.fuse(fused)

        if not self.use_h2_refine:
            logits = self.head(fused)
            return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

        # D/E/F/G/H/I refinement: recover H/2 detail lost by H/4-only output.
        if self.use_dualfast_h2_refine:
            h2 = self.h2_dual_fusion(x1, fused)
        else:
            h2 = F.interpolate(self.h4_to_h2(fused), size=x1.shape[-2:], mode="bilinear", align_corners=False)
            h2 = h2 + self.h2_skip_gate(x1)
            h2 = self.h2_refine(h2)

        h2_logits = self.h2_head(h2)
        if not self.use_h1_refine:
            return F.interpolate(h2_logits, size=size, mode="bilinear", align_corners=False)

        # E/H refinement: full-resolution correction. H adds only a micro residual
        # correction on top of the H/2 logits, instead of making the whole final
        # prediction depend on a heavier full-res head.
        h1 = F.interpolate(self.h2_to_h1(h2), size=x0.shape[-2:], mode="bilinear", align_corners=False)
        h1 = h1 + self.h1_skip_gate(x0)
        h1 = self.h1_refine(h1)
        h1_logits = self.h1_head(h1)
        if self.use_micro_h1_refine:
            return h1_logits + F.interpolate(h2_logits, size=size, mode="bilinear", align_corners=False)
        return F.interpolate(h1_logits, size=size, mode="bilinear", align_corners=False)


def build_model(
    num_classes: int = 3,
    input_channels: int = 5,
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    if pretrained:
        # Kept for interface compatibility with the repo factory.
        pass
    return ProposedTradeoffFusionNet(
        num_classes=num_classes,
        input_channels=input_channels,
        **kwargs,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for variant in [
        "a_nomamba",
        "b_h32mamba",
        "c_h16h32mamba",
        "d_h2refine",
        "e_h2h1refine",
        "f_h2lite_refine",
        "g_dualfast_h2refine",
        "h_h1micro_refine",
        "i_h2refine_nomamba",
        "j_h1micro_nomamba",
        "k_h1micro_h32mamba",
        "l_h1micro_h16mamba",
    ]:
        model = build_model(num_classes=3, input_channels=5, variant=variant)
        model.eval()
        x = torch.randn(1, 5, 256, 256)
        with torch.inference_mode():
            y = model(x)
        params = sum(p.numel() for p in model.parameters())
        print(variant, tuple(y.shape), f"params={params:,}")
