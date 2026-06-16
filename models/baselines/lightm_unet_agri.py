"""LightM-UNet-Agri: LightM-UNet-style Mamba UNet adapted for crop/weed segmentation.

This is a clean PyTorch adaptation of the paper:
"LightM-UNet: Mamba Assists in Lightweight UNet for Medical Image Segmentation"
(arXiv:2403.05246) for this thesis repo.

Paper-aligned design choices:
- shallow feature extraction with a depthwise convolution layer,
- three consecutive Encoder Blocks,
- Residual Vision Mamba Layers (RVM Layers),
- VSS-style two-branch gated sequence/state-space mixing,
- a Bottleneck Block with four RVM Layers,
- three Decoder Blocks with additive skip fusion, depthwise convolution,
  residual adjustment factors, and bilinear upsampling.

Important adaptation notes:
- supports configurable input_channels, especially 5-channel WeedsGalore input,
- supports configurable num_classes, especially 3-class background/crop/weed,
- returns raw logits [B, num_classes, H, W] with no softmax/sigmoid,
- can optionally use mamba_ssm.Mamba when installed; otherwise falls back to a
  CPU-safe depthwise Conv1d sequence mixer with the same two-branch VSS shape.

This is not a copied nnU-Net trainer. It is a repo-compatible model module.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


try:  # optional, not required for smoke tests or CPU/Pi fallback
    from mamba_ssm import Mamba as _MambaSSM  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    _MambaSSM = None


def _use_real_mamba(flag: str | bool) -> bool:
    if isinstance(flag, bool):
        return bool(flag) and _MambaSSM is not None
    text = str(flag).lower().strip()
    if text in {"1", "true", "yes", "on"}:
        return _MambaSSM is not None
    if text in {"auto", "available"}:
        return _MambaSSM is not None
    return False


class DepthwiseConvBNAct(nn.Module):
    """Depthwise + pointwise conv. Used as the paper's lightweight DWConv primitive."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        act: str = "silu",
    ):
        super().__init__()
        padding = kernel_size // 2
        activation: nn.Module
        if act == "relu":
            activation = nn.ReLU(inplace=True)
        elif act == "gelu":
            activation = nn.GELU()
        else:
            activation = nn.SiLU(inplace=True)
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            activation,
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ShallowDWStem(nn.Module):
    """Paper-style shallow DWConv stem; keeps full spatial resolution."""

    def __init__(self, input_channels: int, out_channels: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels,
                input_channels,
                kernel_size=3,
                padding=1,
                groups=input_channels,
                bias=False,
            ),
            nn.BatchNorm2d(input_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(input_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class SequenceMixerFallback(nn.Module):
    """CPU-safe fallback for the SSM branch.

    It preserves the official VSS dataflow shape: [B, HW, C] -> [B, HW, C].
    It is not a real selective scan. It is a depthwise Conv1d token mixer used
    only when mamba_ssm is unavailable or disabled.
    """

    def __init__(self, dim: int, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
            bias=True,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # [B, N, C] -> [B, C, N] -> [B, N, C]
        mixed = self.conv(tokens.transpose(1, 2)).transpose(1, 2)
        return self.norm(mixed)


class VSSModule(nn.Module):
    """Vision State-Space-style module used inside RVM.

    Paper-aligned shape:
    branch 1: Linear expansion -> DWConv -> SiLU -> SSM -> LayerNorm
    branch 2: Linear expansion -> SiLU gate
    output: Hadamard product -> Linear projection
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        expand_ratio: float = 0.5,
        use_mamba_ssm: str | bool = "auto",
        d_state: int = 16,
        d_conv: int = 4,
        fallback_kernel: int = 7,
    ):
        super().__init__()
        out_channels = int(out_channels if out_channels is not None else in_channels)
        hidden = int(round(in_channels * expand_ratio))
        self.hidden = hidden
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

        self.branch_x = nn.Linear(in_channels, hidden)
        self.branch_z = nn.Linear(in_channels, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=True)

        self.uses_real_mamba = _use_real_mamba(use_mamba_ssm)
        if self.uses_real_mamba:
            # mamba_ssm.Mamba accepts [B, L, C] and returns [B, L, C].
            self.ssm = _MambaSSM(d_model=hidden, d_state=d_state, d_conv=d_conv, expand=1)  # type: ignore[misc]
            self.ssm_norm = nn.LayerNorm(hidden)
        else:
            self.ssm = SequenceMixerFallback(hidden, kernel_size=fallback_kernel)
            self.ssm_norm = nn.Identity()

        self.out_proj = nn.Linear(hidden, out_channels)

    def forward(self, tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, _ = tokens.shape
        x = self.branch_x(tokens)
        z = F.silu(self.branch_z(tokens))

        # DWConv branch works in 2D before sequence/state-space mixing.
        x2d = x.transpose(1, 2).reshape(b, self.hidden, h, w)
        x2d = self.dwconv(x2d)
        x = x2d.flatten(2).transpose(1, 2)
        x = F.silu(x)

        x = self.ssm(x)
        x = self.ssm_norm(x)
        x = x * z
        return self.out_proj(x)


class RVMLayer(nn.Module):
    """Residual Vision Mamba Layer.

    It uses LayerNorm -> VSSModule, a learnable residual adjustment factor, then
    another LayerNorm + lightweight projection residual. Supports channel growth
    in the last RVM layer of an encoder block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        expand_ratio: float = 2.0,
        use_mamba_ssm: str | bool = "auto",
        d_state: int = 16,
        d_conv: int = 4,
        fallback_kernel: int = 7,
    ):
        super().__init__()
        out_channels = int(out_channels if out_channels is not None else in_channels)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.norm1 = nn.LayerNorm(in_channels)
        self.vss = VSSModule(
            in_channels,
            out_channels,
            expand_ratio=expand_ratio,
            use_mamba_ssm=use_mamba_ssm,
            d_state=d_state,
            d_conv=d_conv,
            fallback_kernel=fallback_kernel,
        )
        self.res_proj = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
        self.alpha = nn.Parameter(torch.tensor(0.1))

        self.norm2 = nn.LayerNorm(out_channels)
        self.proj = nn.Linear(out_channels, out_channels)
        self.beta = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # [B, HW, C]
        mixed = self.vss(self.norm1(tokens), h, w)
        y = self.res_proj(tokens) + self.alpha * mixed
        y = y + self.beta * self.proj(self.norm2(y))
        return y.transpose(1, 2).reshape(b, self.out_channels, h, w)


class EncoderBlock(nn.Module):
    """LightM-UNet encoder block: consecutive RVM layers then max-pooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        expand_ratio: float,
        use_mamba_ssm: str | bool,
        d_state: int,
        d_conv: int,
        fallback_kernel: int,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        current = in_channels
        # Keep channels until the final RVM, where the paper says channels increase.
        for i in range(max(1, int(depth))):
            next_channels = out_channels if i == max(1, int(depth)) - 1 else current
            layers.append(
                RVMLayer(
                    current,
                    next_channels,
                    expand_ratio=expand_ratio,
                    use_mamba_ssm=use_mamba_ssm,
                    d_state=d_state,
                    d_conv=d_conv,
                    fallback_kernel=fallback_kernel,
                )
            )
            current = next_channels
        self.layers = nn.Sequential(*layers)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.layers(x)
        down = self.pool(skip)
        return skip, down


class BottleneckBlock(nn.Module):
    """Four successive RVM layers with unchanged channels/resolution."""

    def __init__(
        self,
        channels: int,
        depth: int = 4,
        expand_ratio: float = 2.0,
        use_mamba_ssm: str | bool = "auto",
        d_state: int = 16,
        d_conv: int = 4,
        fallback_kernel: int = 7,
    ):
        super().__init__()
        self.layers = nn.Sequential(
            *[
                RVMLayer(
                    channels,
                    channels,
                    expand_ratio=expand_ratio,
                    use_mamba_ssm=use_mamba_ssm,
                    d_state=d_state,
                    d_conv=d_conv,
                    fallback_kernel=fallback_kernel,
                )
                for _ in range(int(depth))
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DecoderBlock(nn.Module):
    """LightM-UNet decoder block with additive skip fusion and DWConv decoding."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.in_proj = nn.Conv2d(in_channels, skip_channels, kernel_size=1, bias=False) if in_channels != skip_channels else nn.Identity()
        self.decode = DepthwiseConvBNAct(skip_channels, out_channels, kernel_size=3, act="relu")
        self.res_proj = nn.Conv2d(skip_channels, out_channels, kernel_size=1, bias=False) if skip_channels != out_channels else nn.Identity()
        self.gamma = nn.Parameter(torch.tensor(0.1))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.in_proj(x)
        fused = x + skip
        decoded = self.decode(fused)
        return self.act(self.res_proj(fused) + self.gamma * decoded)


class LightMUNetAgri(nn.Module):
    """2D LightM-UNet-style model for crop/weed/background segmentation."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 5,
        base_channels: int = 32,
        encoder_depths: Sequence[int] = (1, 2, 2),
        bottleneck_depth: int = 4,
        expand_ratio: float = 0.5,
        use_mamba_ssm: str | bool = "auto",
        d_state: int = 16,
        d_conv: int = 4,
        fallback_kernel: int = 7,
        dropout: float = 0.0,
    ):
        super().__init__()
        if len(encoder_depths) != 3:
            raise ValueError("LightMUNetAgri expects exactly three encoder depths, e.g. [1,2,2].")

        c0 = int(base_channels)
        c1, c2, c3 = c0 * 2, c0 * 4, c0 * 8

        self.stem = ShallowDWStem(input_channels, c0)
        self.enc1 = EncoderBlock(c0, c1, int(encoder_depths[0]), expand_ratio, use_mamba_ssm, d_state, d_conv, fallback_kernel)
        self.enc2 = EncoderBlock(c1, c2, int(encoder_depths[1]), expand_ratio, use_mamba_ssm, d_state, d_conv, fallback_kernel)
        self.enc3 = EncoderBlock(c2, c3, int(encoder_depths[2]), expand_ratio, use_mamba_ssm, d_state, d_conv, fallback_kernel)
        self.bottleneck = BottleneckBlock(c3, bottleneck_depth, expand_ratio, use_mamba_ssm, d_state, d_conv, fallback_kernel)

        self.dec3 = DecoderBlock(c3, c3, c2)
        self.dec2 = DecoderBlock(c2, c2, c1)
        self.dec1 = DecoderBlock(c1, c1, c0)
        self.dropout = nn.Dropout2d(float(dropout)) if float(dropout) > 0 else nn.Identity()
        # Paper maps channels to targets with DWConv; this returns raw logits for CE/Dice.
        self.head = nn.Sequential(
            nn.Conv2d(c0, c0, kernel_size=3, padding=1, groups=c0, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
            nn.Conv2d(c0, int(num_classes), kernel_size=1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.Conv1d)):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        f0 = self.stem(x)         # H,   32
        s1, x = self.enc1(f0)     # H,   64 -> H/2
        s2, x = self.enc2(x)      # H/2, 128 -> H/4
        s3, x = self.enc3(x)      # H/4, 256 -> H/8
        x = self.bottleneck(x)    # H/8, 256
        x = self.dec3(x, s3)      # H/4, 128
        x = self.dec2(x, s2)      # H/2, 64
        x = self.dec1(x, s1)      # H,   32
        x = self.dropout(x)
        logits = self.head(x)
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
    return LightMUNetAgri(num_classes=num_classes, input_channels=input_channels, **kwargs)
