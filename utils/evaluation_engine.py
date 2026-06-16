"""Reusable evaluation loop for segmentation accuracy and predictions."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from utils.metrics import confusion_matrix, summarize_metrics
from utils.visualization import save_prediction_visuals


def predict_logits(
    model,
    images: torch.Tensor,
    tta: bool = False,
    logit_biases: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = model(images)
    if tta:
        flipped = torch.flip(images, dims=[3])
        logits = (logits + torch.flip(model(flipped), dims=[3])) / 2.0
    if logit_biases is not None:
        logits = logits + logit_biases.to(logits.device, dtype=logits.dtype).view(1, -1, 1, 1)
    return logits


def evaluate_model(
    model,
    loader,
    device,
    num_classes: int,
    class_names: list[str],
    output_dir: str | Path,
    model_name: str,
    split: str,
    height: int,
    width: int,
    save_predictions: bool = False,
    save_visual_comparisons: bool = False,
    input_channels: int = 5,
    vis_channels: tuple[int, int, int] = (0, 1, 2),
    weed_class_indices: tuple[int, ...] = (2, 3, 4, 5),
    max_batches: int | None = None,
    tta: bool = False,
    use_amp: bool = False,
    amp_dtype: str = "bfloat16",
    channels_last: bool = False,
    logit_biases: tuple[float, ...] | None = None,
) -> tuple[dict, list[dict], np.ndarray]:
    model.eval()
    output_dir = Path(output_dir)
    pred_dir = output_dir.parent / "predictions" / model_name
    if save_predictions or save_visual_comparisons:
        pred_dir.mkdir(parents=True, exist_ok=True)

    total_cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    pred_hist = np.zeros(num_classes, dtype=np.int64)
    target_hist = np.zeros(num_classes, dtype=np.int64)
    per_image_rows: list[dict] = []
    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    iterable = itertools.islice(loader, max_batches) if max_batches is not None else loader
    cuda_amp = use_amp and torch.cuda.is_available()
    autocast_dtype = _resolve_amp_dtype(amp_dtype)
    logit_bias_tensor = torch.tensor(logit_biases, dtype=torch.float32) if logit_biases is not None else None

    with torch.no_grad():
        for images, masks, filenames in tqdm(iterable, desc=f"Evaluating {model_name}", total=total_batches):
            non_blocking = getattr(device, "type", None) == "cuda"
            images_device = images.to(device, non_blocking=non_blocking)
            if channels_last and images_device.ndim == 4:
                images_device = images_device.contiguous(memory_format=torch.channels_last)
            with torch.amp.autocast("cuda", enabled=cuda_amp, dtype=autocast_dtype):
                logits = predict_logits(model, images_device, tta=tta, logit_biases=logit_bias_tensor)
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            masks_np = masks.numpy()

            for idx, (pred, mask, filename) in enumerate(zip(preds, masks_np, filenames)):
                cm = confusion_matrix(pred, mask, num_classes)
                total_cm += cm
                pred_hist += np.bincount(pred.reshape(-1), minlength=num_classes)[:num_classes]
                valid = (mask >= 0) & (mask < num_classes)
                target_hist += np.bincount(mask[valid].reshape(-1), minlength=num_classes)[:num_classes]
                per_image_rows.append(
                    {
                        "filename": filename,
                        **summarize_metrics(cm, class_names, weed_class_indices=weed_class_indices),
                    }
                )
                stem = Path(str(filename)).stem

                if save_predictions:
                    raw_dir = pred_dir / "raw_masks"
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(pred.astype(np.uint8)).save(raw_dir / f"{stem}_pred_raw.png")

                if save_visual_comparisons:
                    save_prediction_visuals(
                        image_tensor=images[idx],
                        target_mask=mask,
                        pred_mask=pred,
                        filename=filename,
                        output_root=pred_dir,
                        input_channels=input_channels,
                        vis_channels=vis_channels,
                        class_names=class_names,
                        weed_class_indices=weed_class_indices,
                    )

    summary = {
        "model": model_name,
        "split": split,
        "images": len(per_image_rows),
        **summarize_metrics(total_cm, class_names, weed_class_indices=weed_class_indices),
        **_class_distribution_metrics("pred", pred_hist, class_names),
        **_class_distribution_metrics("target", target_hist, class_names),
    }
    per_image_csv = output_dir / "per_image" / f"{model_name}_{height}x{width}.csv"
    cm_csv = output_dir / "confusion_matrices" / f"{model_name}_{split}_{height}x{width}.csv"
    per_image_csv.parent.mkdir(parents=True, exist_ok=True)
    cm_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_image_rows).to_csv(per_image_csv, index=False)
    pd.DataFrame(total_cm, index=class_names, columns=class_names).to_csv(cm_csv)
    return summary, per_image_rows, total_cm


def _resolve_amp_dtype(amp_dtype: str):
    key = str(amp_dtype).lower()
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if key in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"Unknown amp dtype '{amp_dtype}'. Use bfloat16 or float16.")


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
