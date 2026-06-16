"""Train/evaluation transforms for multispectral semantic segmentation."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import os
from typing import Sequence

import numpy as np

from data_pipeline.transforms import resize_image, resize_mask

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

try:
    import albumentations as A
    import cv2
    ALBUMENTATIONS_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    A = None
    cv2 = None
    ALBUMENTATIONS_AVAILABLE = False


@dataclass
class ResizeNormalizeFallback:
    """Small deterministic fallback used when Albumentations is unavailable."""

    height: int
    width: int
    mean: Sequence[float] | None = None
    std: Sequence[float] | None = None

    def __call__(self, *, image: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
        image = resize_image(image, self.height, self.width)
        mask = resize_mask(mask, self.height, self.width)
        if self.mean is not None and self.std is not None:
            mean = np.asarray(self.mean, dtype=np.float32).reshape(1, 1, -1)
            std = np.asarray(self.std, dtype=np.float32).reshape(1, 1, -1)
            image = (image.astype(np.float32) - mean) / np.maximum(std, 1e-8)
        return {"image": image.astype(np.float32), "mask": mask.astype(np.int64)}


def describe_augmentation_pipeline() -> str:
    """Return human-readable description of active augmentation pipeline.
    
    Returns:
        "albumentations (strong)" if available, "fallback (weak)" otherwise
    """
    if ALBUMENTATIONS_AVAILABLE:
        return "albumentations (strong)"
    return "fallback (weak)"


def build_transforms(
    height: int,
    width: int,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    train: bool = False,
    augment: bool = True,
):
    """Build the old notebook augmentation policy in a reusable form.
    
    Uses albumentations if available for strong augmentation (rotations, flips, affine,
    noise, gamma, coarse dropout). Falls back to deterministic resize + normalize if
    albumentations is not installed.
    """
    if not ALBUMENTATIONS_AVAILABLE:
        return ResizeNormalizeFallback(height=height, width=width, mean=mean, std=std)

    normalize = []
    if mean is not None and std is not None:
        normalize.append(A.Normalize(mean=mean, std=std, max_pixel_value=1.0))

    if train and augment:
        return A.Compose(
            [
                A.Resize(height, width),
                A.RandomRotate90(p=0.5),
                A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Affine(translate_percent=0.0625, scale=(0.9, 1.1), p=0.3),
                A.MultiplicativeNoise(multiplier=(0.8, 1.2), per_channel=False, p=0.4),
                A.GaussNoise(p=0.2),
                A.RandomGamma(gamma_limit=(80, 120), p=0.2),
                _coarse_dropout(),
                *normalize,
            ]
        )
    return A.Compose([A.Resize(height, width), *normalize])


def _coarse_dropout():
    params = inspect.signature(A.CoarseDropout).parameters
    if "num_holes_range" in params:
        return A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(16, 64),
            hole_width_range=(16, 64),
            fill=0,
            p=0.2,
        )
    return A.CoarseDropout(max_holes=4, max_height=64, max_width=64, fill_value=0, p=0.2)
