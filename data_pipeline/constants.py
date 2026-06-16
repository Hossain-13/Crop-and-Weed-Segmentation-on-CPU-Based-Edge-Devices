"""Shared dataset constants for the agricultural segmentation task."""

from __future__ import annotations

from typing import Iterable


RAW_CLASS_NAMES = [
    "background",
    "crop",
    "amaranth",
    "barnyard_grass",
    "quickweed",
    "weed_other",
]

# Training target used by the current pipeline. The four original weed
# subclasses are merged because the 6-class setup was unstable on this dataset.
CLASS_NAMES = [
    "background",
    "crop",
    "weed",
]
NUM_CLASSES = len(CLASS_NAMES)
IGNORE_INDEX = 255
CLASS_SCHEMA = "weedsgalore_3class_v1"
STATS_CACHE_NAME = "stats_cache_3class.json"

RAW_TO_TRAIN_ID = {
    0: 0,  # background
    1: 1,  # crop
    2: 2,  # amaranth -> weed
    3: 2,  # barnyard_grass -> weed
    4: 2,  # quickweed -> weed
    5: 2,  # weed_other -> weed
}

# Canonical multispectral order used by the old working notebooks.
BAND_ORDER = ["R", "G", "B", "RE", "NIR"]
INPUT_CHANNELS = len(BAND_ORDER)
DEFAULT_VIS_CHANNELS = (0, 1, 2)

WEED_CLASS_INDICES = (2,)
PRIMARY_WEED_CLASS_INDEX = 2
FOREGROUND_CLASS_INDICES = (1, 2)

# Median-frequency weights still come from the dataset histogram. These are only
# a mild extra emphasis for the agronomic target classes.
CLASS_WEIGHT_SCALE = [1.0, 1.2, 1.2]


def parse_class_names(value: str | Iterable[str] | None, num_classes: int = NUM_CLASSES) -> list[str]:
    """Return validated class names from a comma-separated string or iterable."""
    if value is None:
        names = CLASS_NAMES[:num_classes]
    elif isinstance(value, str):
        names = [part.strip() for part in value.split(",") if part.strip()]
    else:
        names = [str(part).strip() for part in value if str(part).strip()]
    if len(names) != num_classes:
        raise ValueError(f"Expected {num_classes} class names, got {len(names)}: {names}")
    return names


def parse_indices(value: str | Iterable[int] | None, default: Iterable[int]) -> tuple[int, ...]:
    """Parse integer index lists used by CLI arguments."""
    if value is None:
        return tuple(int(x) for x in default)
    if isinstance(value, str):
        return tuple(int(part.strip()) for part in value.split(",") if part.strip())
    return tuple(int(x) for x in value)
