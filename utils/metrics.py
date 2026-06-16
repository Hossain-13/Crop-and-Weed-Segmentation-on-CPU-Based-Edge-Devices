"""Segmentation metrics for integer class maps."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np


def confusion_matrix(pred, target, num_classes: int) -> np.ndarray:
    pred = np.asarray(pred).astype(np.int64).reshape(-1)
    target = np.asarray(target).astype(np.int64).reshape(-1)
    valid = (target >= 0) & (target < num_classes)
    encoded = num_classes * target[valid] + pred[valid]
    return np.bincount(encoded, minlength=num_classes**2).reshape(num_classes, num_classes)


def per_class_iou(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0) - tp
    return np.divide(tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)


def per_class_dice(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    return np.divide(2 * tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)


def pixel_accuracy(cm: np.ndarray) -> float:
    total = cm.sum()
    return float(np.diag(cm).sum() / total) if total else float("nan")


def mean_accuracy(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(np.float64)
    totals = cm.sum(axis=1)
    acc = np.divide(tp, totals, out=np.full_like(tp, np.nan), where=totals > 0)
    return float(np.nanmean(acc))


def detect_prediction_collapse(
    pred_hist: np.ndarray,
    class_names: Optional[List[str]] = None,
    threshold: float = 0.90,
) -> Optional[str]:
    """Detect if predictions collapse to a single dominant class.
    
    Args:
        pred_hist: Per-class prediction histogram
        class_names: Optional class names for logging
        threshold: Fraction threshold to consider as collapse (default 0.90)
        
    Returns:
        Warning message if collapse detected, None otherwise
    """
    total = pred_hist.sum()
    if total == 0:
        return None
    
    dominant_idx = int(np.argmax(pred_hist))
    dominant_frac = float(pred_hist[dominant_idx] / total)
    
    if dominant_frac >= threshold:
        class_name = class_names[dominant_idx] if class_names else f"class_{dominant_idx}"
        return (
            f"WARNING: Prediction collapse detected: "
            f"class '{class_name}' predicted for {dominant_frac*100:.1f}% of pixels"
        )
    return None


def summarize_metrics(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    weed_class_index: int = 2,
    weed_class_indices: Iterable[int] = (2,),
    foreground_class_indices: Iterable[int] | None = None,
) -> Dict[str, float]:
    ious = per_class_iou(cm)
    dices = per_class_dice(cm)
    names = class_names or [f"class_{i}" for i in range(len(ious))]
    weed_indices = [idx for idx in weed_class_indices if idx < len(ious)]
    if not weed_indices and any(str(name).lower() == "weed" for name in names):
        weed_indices = [idx for idx, name in enumerate(names) if str(name).lower() == "weed"]
    foreground_indices = (
        [idx for idx in foreground_class_indices if idx < len(ious)]
        if foreground_class_indices is not None
        else list(range(1, len(ious)))
    )
    metrics: Dict[str, float] = {
        "mIoU": float(np.nanmean(ious)),
        "mean_dice": float(np.nanmean(dices)),
        "foreground_mIoU": float(np.nanmean(ious[foreground_indices])) if foreground_indices else float("nan"),
        "foreground_mean_dice": float(np.nanmean(dices[foreground_indices])) if foreground_indices else float("nan"),
        "pixel_accuracy": pixel_accuracy(cm),
        "mean_accuracy": mean_accuracy(cm),
        "weed_macro_iou": float(np.nanmean(ious[weed_indices])) if weed_indices else float("nan"),
        "weed_macro_dice": float(np.nanmean(dices[weed_indices])) if weed_indices else float("nan"),
    }
    for idx, name in enumerate(names):
        key = name.strip().replace(" ", "_").lower()
        metrics[f"iou_{idx}_{key}"] = float(ious[idx])
        metrics[f"dice_{idx}_{key}"] = float(dices[idx])
        metrics[f"{key}_iou"] = float(ious[idx])
        metrics[f"{key}_dice"] = float(dices[idx])
    weed_species_names = {"amaranth", "barnyard_grass", "quickweed", "weed_other"}
    species_indices = [
        idx for idx, name in enumerate(names)
        if name.strip().replace(" ", "_").lower() in weed_species_names
    ]
    if species_indices:
        metrics["weed_species_macro_iou"] = float(np.nanmean(ious[species_indices]))
        metrics["weed_species_macro_dice"] = float(np.nanmean(dices[species_indices]))
    return metrics
