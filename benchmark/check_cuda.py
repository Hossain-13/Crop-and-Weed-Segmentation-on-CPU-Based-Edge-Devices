"""Verify CUDA training support for NVIDIA lab machines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.constants import NUM_CLASSES
from models.model_registry import get_model
from utils.device_utils import get_device
from utils.logging_utils import append_history, log_script_error, log_script_start
from utils.losses import build_loss


def parse_args():
    p = argparse.ArgumentParser(description="Check CUDA, AMP, and one tiny segmentation train step.")
    p.add_argument("--model", default="lraspp_mobilenetv3_large")
    p.add_argument("--input-channels", type=int, default=5)
    p.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--cuda-device", type=int, default=0)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp-dtype", default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--tiny-only", action="store_true")
    return p.parse_args()


def build_tiny_model(input_channels: int, num_classes: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(16, num_classes, kernel_size=1),
    )


def main():
    args = parse_args()
    log_script_start("check_cuda.py", args)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. Check NVIDIA driver and CUDA PyTorch install.")

        torch.cuda.set_device(args.cuda_device)
        device = get_device("cuda")
        index = torch.cuda.current_device()
        print(f"PyTorch: {torch.__version__}")
        print(f"torch.version.cuda: {torch.version.cuda}")
        print(f"CUDA device: {index} {torch.cuda.get_device_name(index)}")
        print(f"Capability: {torch.cuda.get_device_capability(index)}")

        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

        model_name = "tiny_cnn" if args.tiny_only else args.model
        model = (
            build_tiny_model(args.input_channels, args.num_classes)
            if args.tiny_only
            else get_model(args.model, args.num_classes, args.input_channels, pretrained=False)
        )
        model = model.to(device).train()

        x = torch.randn(1, args.input_channels, args.height, args.width, device=device)
        y = torch.randint(0, args.num_classes, (1, args.height, args.width), device=device)
        dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and dtype is torch.float16)
        criterion = build_loss("ce_dice", [0.1, 2.0, 1.2][: args.num_classes]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=args.amp, dtype=dtype):
            logits = model(x)
            loss = criterion(logits, y)
        expected = (1, args.num_classes, args.height, args.width)
        if tuple(logits.shape) != expected:
            raise RuntimeError(f"Forward failed: got {tuple(logits.shape)}, expected {expected}")

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()

        print(f"CUDA forward/backward OK: {model_name} -> {tuple(logits.shape)}, loss={float(loss.detach().cpu()):.4f}")
        append_history(f"check_cuda.py passed for {model_name}; device={torch.cuda.get_device_name(index)}")
    except Exception as exc:
        log_script_error("check_cuda.py", exc)
        raise


if __name__ == "__main__":
    main()
