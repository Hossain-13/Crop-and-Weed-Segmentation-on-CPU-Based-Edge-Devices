"""Dataset statistics and class-weight helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from data_pipeline.constants import (
    BAND_ORDER,
    CLASS_NAMES,
    CLASS_SCHEMA,
    CLASS_WEIGHT_SCALE,
    IGNORE_INDEX,
    NUM_CLASSES,
    RAW_CLASS_NAMES,
    RAW_TO_TRAIN_ID,
    STATS_CACHE_NAME,
)
from data_pipeline.agri_dataset import AgriSegmentationDataset
from data_pipeline.dataset_registry import load_dataset_config


def stats_cache_path(
    data_root: str | Path,
    dataset_name: str | None = "weedsgalore",
    dataset_config_name: str | None = None,
    class_mode: str | None = None,
    dataset_config: dict[str, Any] | None = None,
) -> Path:
    root = Path(data_root)
    config = dataset_config or load_dataset_config(
        dataset_config_name=dataset_config_name,
        dataset_name=dataset_name or "weedsgalore",
        class_mode=class_mode,
    )
    cache_name = STATS_CACHE_NAME if config["dataset_config_name"] == "weedsgalore_3class" else f"stats_cache_{config['dataset_config_name']}.json"
    return (root / str(config["dataset_name"]) if config.get("dataset_name") else root) / cache_name


def load_dataset_stats(
    data_root: str | Path,
    dataset_name: str | None = "weedsgalore",
    split: str = "train",
    num_classes: int = NUM_CLASSES,
    input_channels: int = len(BAND_ORDER),
    compute_if_missing: bool = True,
    force_recompute: bool = False,
    sample_limit: int | None = None,
    dataset_config_name: str | None = None,
    class_mode: str | None = None,
    dataset_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load cached train statistics or compute them from raw normalized samples."""
    config = dataset_config or load_dataset_config(
        dataset_config_name=dataset_config_name,
        dataset_name=dataset_name or "weedsgalore",
        class_mode=class_mode,
    )
    cache = stats_cache_path(data_root, dataset_name, dataset_config_name, class_mode, config)
    if cache.exists() and not force_recompute:
        with cache.open("r", encoding="utf-8") as f:
            stats = json.load(f)
        if _stats_compatible(stats, num_classes, input_channels, config):
            return stats
    if not compute_if_missing:
        raise FileNotFoundError(f"Stats cache not found or incompatible: {cache}")
    stats = compute_dataset_stats(
        data_root=data_root,
        dataset_name=dataset_name,
        split=split,
        num_classes=num_classes,
        input_channels=input_channels,
        sample_limit=sample_limit,
        dataset_config_name=config["dataset_config_name"],
        dataset_config=config,
    )
    if sample_limit is None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    return stats


def compute_dataset_stats(
    data_root: str | Path,
    dataset_name: str | None = "weedsgalore",
    split: str = "train",
    num_classes: int = NUM_CLASSES,
    input_channels: int = len(BAND_ORDER),
    sample_limit: int | None = None,
    dataset_config_name: str | None = None,
    class_mode: str | None = None,
    dataset_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = dataset_config or load_dataset_config(
        dataset_config_name=dataset_config_name,
        dataset_name=dataset_name or "weedsgalore",
        class_mode=class_mode,
    )
    ds = AgriSegmentationDataset(
        data_root=data_root,
        split=split,
        height=None,
        width=None,
        input_channels=input_channels,
        dataset_name=str(config["dataset_name"]),
        num_classes=num_classes,
        ignore_index=int(config.get("ignore_index", IGNORE_INDEX)),
        transform=None,
        mask_remap=None,
        dataset_config_name=str(config["dataset_config_name"]),
        dataset_config=config,
    )
    n = len(ds) if sample_limit is None else min(len(ds), sample_limit)
    channel_sum = np.zeros(input_channels, dtype=np.float64)
    channel_sum_sq = np.zeros(input_channels, dtype=np.float64)
    class_hist = np.zeros(num_classes, dtype=np.int64)
    pixel_count = 0

    for idx in tqdm(range(n), desc="Computing dataset stats", unit="image"):
        image, mask = ds.get_raw(idx)
        image = image[:, :, :input_channels].astype(np.float32)
        h, w, c = image.shape
        pixel_count += h * w
        flat = image.reshape(-1, c)
        channel_sum += flat.sum(axis=0)
        channel_sum_sq += np.square(flat).sum(axis=0)

        valid = mask != IGNORE_INDEX
        vals, counts = np.unique(mask[valid], return_counts=True)
        for value, count in zip(vals, counts):
            if 0 <= value < num_classes:
                class_hist[int(value)] += int(count)

    mean = channel_sum / max(pixel_count, 1)
    var = channel_sum_sq / max(pixel_count, 1) - np.square(mean)
    stats = {
        "mean": mean.tolist(),
        "std": np.sqrt(np.maximum(var, 1e-8)).tolist(),
        "class_hist": class_hist.tolist(),
        "pixel_count": int(pixel_count),
        "sample_count": int(n),
        "sample_limit": sample_limit,
        "band_order": list(config.get("band_order", BAND_ORDER))[:input_channels],
        "class_names": list(config.get("class_names", CLASS_NAMES[:num_classes]))[:num_classes],
        "raw_class_names": RAW_CLASS_NAMES,
        "raw_to_train_id": {str(k): int(v) for k, v in (config.get("label_mapping") or RAW_TO_TRAIN_ID).items()},
        "class_schema": str(config["dataset_config_name"]),
        "dataset_config_name": str(config["dataset_config_name"]),
        "dataset_name": str(config["dataset_name"]),
        "class_mode": str(config.get("class_mode", "")),
        "normalization": f"{config.get('normalization_mode', 'per_image_minmax')}_then_dataset_mean_std",
    }
    return stats


def compute_class_weights(
    class_hist: list[int] | np.ndarray,
    class_weight_scale: list[float] | np.ndarray | None = None,
    clip_min: float = 0.1,
    clip_max: float = 20.0,
) -> list[float]:
    """Median-frequency class weights with optional agronomic class scaling."""
    hist = np.asarray(class_hist, dtype=np.float64)
    freq = hist / max(float(hist.sum()), 1e-8)
    nonzero = freq[freq > 0]
    median = float(np.median(nonzero)) if nonzero.size else 1.0
    weights = median / np.maximum(freq, 1e-8)
    if class_weight_scale is not None:
        scale = np.asarray(class_weight_scale, dtype=np.float64)
        if scale.shape[0] == weights.shape[0]:
            weights = weights * scale
    return np.clip(weights, clip_min, clip_max).astype(float).tolist()


def default_class_weights(stats: dict[str, Any], use_scale: bool = True) -> list[float]:
    scale = CLASS_WEIGHT_SCALE if use_scale else None
    return compute_class_weights(stats["class_hist"], class_weight_scale=scale)


def _stats_compatible(
    stats: dict[str, Any],
    num_classes: int,
    input_channels: int,
    dataset_config: dict[str, Any] | None = None,
) -> bool:
    if dataset_config is not None:
        return (
            stats.get("dataset_config_name", stats.get("class_schema")) == dataset_config["dataset_config_name"]
            and stats.get("sample_limit") is None
            and len(stats.get("mean", [])) >= input_channels
            and len(stats.get("class_hist", [])) == num_classes
            and stats.get("class_names") == list(dataset_config.get("class_names", []))[:num_classes]
        )
    return (
        stats.get("class_schema") == CLASS_SCHEMA
        and stats.get("sample_limit") is None
        and len(stats.get("mean", [])) >= input_channels
        and len(stats.get("class_hist", [])) == num_classes
        and stats.get("class_names") == CLASS_NAMES[:num_classes]
    )
