"""Reusable training loop pieces for segmentation models."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from utils.metrics import confusion_matrix, summarize_metrics, detect_prediction_collapse


def build_scheduler(optimizer, scheduler_type: str, epochs: int, warmup_epochs: int = 0):
    key = scheduler_type.lower()

    def cosine_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))

    def poly_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return max(0.0, (1 - progress) ** 0.9)

    if key == "none":
        return None
    return torch.optim.lr_scheduler.LambdaLR(optimizer, poly_lambda if key == "poly" else cosine_lambda)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    epoch: int,
    accumulation_steps: int = 1,
    grad_clip: float = 1.0,
    max_batches: int | None = None,
    use_amp: bool = False,
    amp_dtype: str = "bfloat16",
    channels_last: bool = False,
    scaler=None,
    ema=None,
) -> float:
    model.train()
    total_loss = 0.0
    seen = 0
    cuda_amp = use_amp and torch.cuda.is_available()
    autocast_dtype = _resolve_amp_dtype(amp_dtype)
    use_scaler = cuda_amp and autocast_dtype is torch.float16
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    iterable = itertools.islice(loader, max_batches) if max_batches is not None else loader
    bar = tqdm(iterable, desc=f"Epoch {epoch} train", unit="batch", total=total_batches)
    optimizer.zero_grad(set_to_none=True)

    for step, (images, masks, _) in enumerate(bar, start=1):
        non_blocking = getattr(device, "type", None) == "cuda"
        images = images.to(device, non_blocking=non_blocking)
        if channels_last and images.ndim == 4:
            images = images.contiguous(memory_format=torch.channels_last)
        masks = masks.to(device, non_blocking=non_blocking).long()
        with torch.amp.autocast("cuda", enabled=cuda_amp, dtype=autocast_dtype):
            loss = criterion(model(images), masks)
        loss_value = float(loss.item())
        scaled_loss = loss / max(accumulation_steps, 1)
        if scaler.is_enabled():
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        if step % accumulation_steps == 0 or step == total_batches:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        batch_size = int(images.shape[0])
        total_loss += loss_value * batch_size
        seen += batch_size
        bar.set_postfix(loss=f"{loss_value:.4f}")
    return total_loss / max(seen, 1)


def validate_one_epoch(
    model,
    loader,
    criterion,
    device,
    num_classes: int,
    class_names: list[str],
    epoch: int,
    ignore_index: int = 255,
    weed_class_indices: tuple[int, ...] | None = None,
    max_batches: int | None = None,
    use_amp: bool = False,
    amp_dtype: str = "bfloat16",
    channels_last: bool = False,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    seen = 0
    cm_total = np.zeros((num_classes, num_classes), dtype=np.int64)
    pred_hist = np.zeros(num_classes, dtype=np.int64)
    target_hist = np.zeros(num_classes, dtype=np.int64)
    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    iterable = itertools.islice(loader, max_batches) if max_batches is not None else loader
    bar = tqdm(iterable, desc=f"Epoch {epoch} val", unit="batch", total=total_batches)
    cuda_amp = use_amp and torch.cuda.is_available()
    autocast_dtype = _resolve_amp_dtype(amp_dtype)
    with torch.no_grad():
        for images, masks, _ in bar:
            non_blocking = getattr(device, "type", None) == "cuda"
            images = images.to(device, non_blocking=non_blocking)
            if channels_last and images.ndim == 4:
                images = images.contiguous(memory_format=torch.channels_last)
            masks = masks.to(device, non_blocking=non_blocking).long()
            with torch.amp.autocast("cuda", enabled=cuda_amp, dtype=autocast_dtype):
                logits = model(images)
                loss = criterion(logits, masks)
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            masks_np = masks.detach().cpu().numpy()
            for pred, mask in zip(preds, masks_np):
                cm_total += confusion_matrix(pred, mask, num_classes)
                pred_hist += np.bincount(pred.reshape(-1), minlength=num_classes)[:num_classes]
                valid = (mask >= 0) & (mask < num_classes)
                target_hist += np.bincount(mask[valid].reshape(-1), minlength=num_classes)[:num_classes]
            batch_size = int(images.shape[0])
            total_loss += float(loss.item()) * batch_size
            seen += batch_size
            bar.set_postfix(loss=f"{float(loss.item()):.4f}")
    metrics = summarize_metrics(cm_total, class_names, weed_class_indices=weed_class_indices or ())
    metrics["val_loss"] = total_loss / max(seen, 1)
    metrics.update(_class_distribution_metrics("pred", pred_hist, class_names))
    metrics.update(_class_distribution_metrics("target", target_hist, class_names))
    metrics["_confusion_matrix"] = cm_total
    
    # Detect prediction collapse
    collapse_warning = detect_prediction_collapse(pred_hist, class_names, threshold=0.90)
    if collapse_warning:
        metrics["_collapse_warning"] = collapse_warning
    
    return metrics


def save_checkpoint(path: Path, model, optimizer, epoch: int, best_score: float, args: Any, scheduler=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_to_save = _unwrap_model(model)
    checkpoint = {
        "epoch": epoch,
        "model": _state_dict_to_cpu(model_to_save.state_dict()),
        "optimizer": _optimizer_state_to_cpu(optimizer.state_dict()),
        "best_score": best_score,
        "best_miou": best_score,
        "args": vars(args) if hasattr(args, "__dict__") else args,
    }
    if scheduler is not None:
        checkpoint["scheduler"] = _optimizer_state_to_cpu(scheduler.state_dict())
    torch.save(checkpoint, path)


def load_training_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    device="cpu",
    scheduler=None,
    filter_mismatched: bool = False,
) -> tuple[int, float]:
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
    cleaned_state = {k.replace("module.", ""): v for k, v in state.items()}
    if filter_mismatched:
        target_state = model.state_dict()
        cleaned_state = {
            key: value
            for key, value in cleaned_state.items()
            if key in target_state and getattr(target_state[key], "shape", None) == getattr(value, "shape", None)
        }
    model.load_state_dict(cleaned_state, strict=False)
    start_epoch = 1
    best_score = -1.0
    if isinstance(checkpoint, dict):
        if optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            for opt_state in optimizer.state.values():
                for key, value in opt_state.items():
                    if torch.is_tensor(value):
                        opt_state[key] = value.to(device)
        if scheduler is not None and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_score = float(checkpoint.get("best_score", checkpoint.get("best_miou", -1.0)))
    return start_epoch, best_score


class EMAHelper:
    """CPU-shadow EMA copied from the old notebook pipeline."""

    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.backup = None

    @torch.no_grad()
    def update(self, model) -> None:
        for name, value in model.state_dict().items():
            value = value.detach().cpu()
            if name in self.shadow and torch.is_floating_point(value):
                self.shadow[name].mul_(self.decay).add_(value, alpha=1 - self.decay)
            else:
                self.shadow[name] = value.clone()

    @torch.no_grad()
    def store(self, model) -> None:
        self.backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def copy_to(self, model) -> None:
        for name, value in model.state_dict().items():
            if name in self.shadow:
                value.copy_(self.shadow[name].to(value.device))

    @torch.no_grad()
    def restore(self, model) -> None:
        if self.backup is None:
            return
        for name, value in model.state_dict().items():
            if name in self.backup:
                value.copy_(self.backup[name].to(value.device))
        self.backup = None


def _state_dict_to_cpu(state_dict):
    return {key: value.detach().cpu() if torch.is_tensor(value) else value for key, value in state_dict.items()}


def _unwrap_model(model):
    return getattr(model, "_orig_mod", model)


def _optimizer_state_to_cpu(state_dict):
    def move(value):
        if torch.is_tensor(value):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        if isinstance(value, list):
            return [move(v) for v in value]
        if isinstance(value, tuple):
            return tuple(move(v) for v in value)
        return value

    return move(state_dict)


def _class_distribution_metrics(prefix: str, hist: np.ndarray, class_names: list[str]) -> dict[str, float]:
    total = int(hist.sum())
    if total <= 0:
        return {
            f"{prefix}_dominant_class": -1,
            f"{prefix}_dominant_fraction": float("nan"),
        }
    fractions = hist.astype(np.float64) / float(total)
    dominant = int(np.argmax(hist))
    metrics: dict[str, float] = {
        f"{prefix}_dominant_class": dominant,
        f"{prefix}_dominant_fraction": float(fractions[dominant]),
    }
    for idx, fraction in enumerate(fractions):
        name = class_names[idx].strip().replace(" ", "_").lower() if idx < len(class_names) else f"class_{idx}"
        metrics[f"{prefix}_frac_{idx}_{name}"] = float(fraction)
    return metrics


def _resolve_amp_dtype(amp_dtype: str):
    key = str(amp_dtype).lower()
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if key in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"Unknown amp dtype '{amp_dtype}'. Use bfloat16 or float16.")
