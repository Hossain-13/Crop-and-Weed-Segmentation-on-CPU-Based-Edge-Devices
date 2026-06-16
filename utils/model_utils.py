"""Model adaptation and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch import nn

from utils.logging_utils import append_history


class LogitsOnlyWrapper(nn.Module):
    """Normalize torchvision-style dict outputs to logits tensors."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, dict):
            return out["out"]
        if isinstance(out, (list, tuple)):
            return out[0]
        return out


def find_first_conv(module: nn.Module) -> Optional[nn.Conv2d]:
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            return child
    return None


def replace_first_conv(module: nn.Module, input_channels: int, model_name: str) -> None:
    conv = find_first_conv(module)
    if conv is None or conv.in_channels == input_channels:
        return
    new_conv = nn.Conv2d(
        input_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups if conv.groups == 1 else 1,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        if input_channels < conv.in_channels:
            new_conv.weight.copy_(conv.weight[:, :input_channels])
        else:
            new_conv.weight[:, : conv.in_channels].copy_(conv.weight)
            extra = conv.weight.mean(dim=1, keepdim=True).repeat(1, input_channels - conv.in_channels, 1, 1)
            new_conv.weight[:, conv.in_channels :].copy_(extra)
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    _replace_module(module, conv, new_conv)
    append_history(
        f"{model_name}: adapted first convolution from {conv.in_channels} to {input_channels} input channels."
    )


def _replace_module(root: nn.Module, old: nn.Module, new: nn.Module) -> bool:
    for name, child in root.named_children():
        if child is old:
            setattr(root, name, new)
            return True
        if _replace_module(child, old, new):
            return True
    return False


def load_checkpoint(model: nn.Module, checkpoint: str | Path, device: str = "cpu") -> None:
    ckpt = torch.load(checkpoint, map_location=device)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    current = model.state_dict()
    clean_state = {}
    skipped = []
    for key, value in state.items():
        clean_key = key.replace("module.", "")
        if clean_key in current and current[clean_key].shape == value.shape:
            clean_state[clean_key] = value
        else:
            skipped.append(clean_key)
    model.load_state_dict(clean_state, strict=False)
    if skipped:
        append_history(f"Skipped {len(skipped)} incompatible checkpoint tensors from {checkpoint}")
    append_history(f"Loaded checkpoint from {checkpoint}")


def get_encoder_module(model: nn.Module) -> Optional[nn.Module]:
    """Best-effort encoder/backbone lookup for discriminative fine-tuning."""
    candidates = [model]
    if isinstance(model, LogitsOnlyWrapper):
        candidates.insert(0, model.model)
    for candidate in candidates:
        for attr in ("encoder", "backbone", "segformer"):
            module = getattr(candidate, attr, None)
            if isinstance(module, nn.Module):
                return module
        inner = getattr(candidate, "model", None)
        if isinstance(inner, nn.Module):
            for attr in ("encoder", "backbone", "segformer"):
                module = getattr(inner, attr, None)
                if isinstance(module, nn.Module):
                    return module
    return None


def split_encoder_head_parameters(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return encoder parameters and the remaining trainable parameters."""
    encoder = get_encoder_module(model)
    if encoder is None:
        return [], [p for p in model.parameters()]
    encoder_params = list(encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    return encoder_params, head_params


def set_encoder_trainable(model: nn.Module, trainable: bool) -> int:
    """Freeze/unfreeze the encoder when one can be identified."""
    encoder = get_encoder_module(model)
    if encoder is None:
        return 0
    count = 0
    for param in encoder.parameters():
        param.requires_grad = trainable
        count += int(param.numel())
    return count
