"""Foreground-aware sampling helpers for imbalanced segmentation datasets."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from torch.utils.data import WeightedRandomSampler

from data_pipeline.constants import FOREGROUND_CLASS_INDICES, IGNORE_INDEX


def compute_foreground_sample_weights(
    dataset,
    foreground_class_indices: Iterable[int] = FOREGROUND_CLASS_INDICES,
    min_weight: float = 1.0,
    max_weight: float = 5.0,
) -> list[float]:
    """Give images with crop/weed pixels more sampling probability."""
    fg_ids = tuple(int(x) for x in foreground_class_indices)
    fractions = []
    for idx in range(len(dataset)):
        mask = dataset.get_mask(idx) if hasattr(dataset, "get_mask") else dataset.get_raw(idx)[1]
        valid = mask != IGNORE_INDEX
        valid_count = int(valid.sum())
        if valid_count == 0:
            fractions.append(0.0)
            continue
        fg_fraction = float(np.isin(mask, fg_ids).sum() / valid_count)
        fractions.append(fg_fraction)

    arr = np.asarray(fractions, dtype=np.float64)
    if arr.max(initial=0.0) <= 0:
        return [float(min_weight)] * len(fractions)

    scaled = np.sqrt(arr / max(float(arr.max()), 1e-8))
    weights = min_weight + (max_weight - min_weight) * scaled
    return np.clip(weights, min_weight, max_weight).astype(float).tolist()


def build_weighted_sampler(weights: list[float], repeat_factor: int = 1) -> WeightedRandomSampler:
    """Build a replacement sampler, repeating base weights when the dataset is repeated."""
    repeated = weights * max(1, int(repeat_factor))
    return WeightedRandomSampler(weights=repeated, num_samples=len(repeated), replacement=True)
