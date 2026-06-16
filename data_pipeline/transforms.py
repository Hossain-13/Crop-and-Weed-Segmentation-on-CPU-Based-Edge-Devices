"""Deterministic inference transforms."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def resize_image(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    Resize HWC image without quantizing multispectral float bands.

    Uses OpenCV float32 resizing when available. This preserves spectral values
    better than converting each band to uint8 before PIL resize.
    """
    image = np.asarray(image)

    if image.ndim == 2:
        image = image[:, :, None]

    image = image.astype(np.float32, copy=False)

    try:
        import cv2

        channels = []
        for c in range(image.shape[2]):
            resized_c = cv2.resize(
                image[:, :, c],
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
            channels.append(resized_c)

        return np.stack(channels, axis=-1).astype(np.float32)

    except ImportError:
        # Last-resort fallback. This path should not be used in final training.
        from PIL import Image
        import warnings

        warnings.warn(
            "opencv-python is not installed. Falling back to PIL resize, "
            "which may quantize float multispectral bands. Install opencv-python.",
            RuntimeWarning,
        )

        channels = []
        for c in range(image.shape[2]):
            band = image[:, :, c]
            bmin = float(np.nanmin(band))
            bmax = float(np.nanmax(band))
            if bmax > bmin:
                band_u8 = ((band - bmin) / (bmax - bmin) * 255.0).clip(0, 255).astype(np.uint8)
            else:
                band_u8 = np.zeros_like(band, dtype=np.uint8)

            pil = Image.fromarray(band_u8)
            pil = pil.resize((width, height), Image.Resampling.BILINEAR)
            resized = np.asarray(pil).astype(np.float32) / 255.0
            channels.append(resized)

        return np.stack(channels, axis=-1).astype(np.float32)


def resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize class-index mask with nearest-neighbor interpolation."""
    mask = np.asarray(mask)

    try:
        import cv2

        resized = cv2.resize(
            mask.astype(np.int64),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        return resized.astype(np.int64)

    except ImportError:
        from PIL import Image
        import warnings

        warnings.warn(
            "opencv-python is not installed. Falling back to PIL nearest resize for mask.",
            RuntimeWarning,
        )

        pil = Image.fromarray(mask.astype(np.uint8))
        pil = pil.resize((width, height), Image.Resampling.NEAREST)
        return np.asarray(pil).astype(np.int64)


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    if not np.issubdtype(image.dtype, np.floating):
        max_value = np.iinfo(image.dtype).max if np.issubdtype(image.dtype, np.integer) else 255.0
        image = image.astype(np.float32) / float(max_value)
    else:
        image = image.astype(np.float32)
        if image.min(initial=0) >= 0.0 and image.max(initial=0) > 1.0:
            image = image / 255.0
    return torch.from_numpy(np.transpose(image, (2, 0, 1))).float()


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mask.astype(np.int64))


def _to_uint8_for_resize(channel: np.ndarray) -> np.ndarray:
    if np.issubdtype(channel.dtype, np.integer):
        info = np.iinfo(channel.dtype)
        if info.max == 255:
            return channel.astype(np.uint8)
        return np.clip(channel.astype(np.float32) / max(info.max, 1) * 255.0, 0, 255).astype(np.uint8)
    arr = channel.astype(np.float32)
    if arr.max(initial=0) <= 1.0:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)
