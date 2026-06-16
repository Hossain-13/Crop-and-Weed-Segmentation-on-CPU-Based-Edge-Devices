"""Dataset configuration registry for multi-dataset segmentation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs" / "datasets"

DEFAULT_CLASS_MODES = {
    "weedsgalore": "3class",
    "weedmap": "3class",
    "phenobench": "3class",
    "cropandweed": "3class",
}


def list_available_dataset_configs() -> list[str]:
    if not CONFIG_DIR.exists():
        return []
    return sorted(path.stem for path in CONFIG_DIR.glob("*.yaml"))


def list_available_datasets() -> list[str]:
    datasets = set()
    for config_name in list_available_dataset_configs():
        config = load_dataset_config(dataset_config_name=config_name)
        datasets.add(str(config["dataset_name"]))
    return sorted(datasets)


def resolve_dataset_config_name(dataset_name: str, class_mode: str | None = None) -> str:
    if not dataset_name:
        raise ValueError("dataset_name is required when dataset_config_name is not provided.")
    dataset_name = str(dataset_name).strip()
    class_mode = (class_mode or DEFAULT_CLASS_MODES.get(dataset_name) or "").strip()
    if not class_mode:
        raise ValueError(
            f"No class_mode provided for dataset '{dataset_name}' and no default is registered. "
            f"Available configs: {list_available_dataset_configs()}"
        )
    return f"{dataset_name}_{class_mode}"


def load_dataset_config(
    dataset_config_name: str | None = None,
    dataset_name: str | None = None,
    class_mode: str | None = None,
) -> dict[str, Any]:
    config_name = dataset_config_name or resolve_dataset_config_name(dataset_name or "weedsgalore", class_mode)
    path = CONFIG_DIR / f"{config_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset config '{config_name}' not found at {path}. "
            f"Available configs: {list_available_dataset_configs()}"
        )
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    config.setdefault("dataset_config_name", config_name)
    config.setdefault("result_name", config["dataset_config_name"])
    config.setdefault("ignore_index", 255)
    config.setdefault("image_extensions", [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"])
    config.setdefault("mask_extensions", [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"])
    config.setdefault("default_vis_channels", [0, 1, 2])
    config.setdefault("weed_class_indices", [])
    _normalize_mapping(config, "label_mapping")
    _normalize_mapping(config, "color_mapping", color_keys=True)
    return config


def get_dataset_result_name(*, dataset_config_name: str | None = None, dataset_name: str | None = None, class_mode: str | None = None) -> str:
    return str(load_dataset_config(dataset_config_name, dataset_name, class_mode)["result_name"])


def get_dataset_class_names(*, dataset_config_name: str | None = None, dataset_name: str | None = None, class_mode: str | None = None) -> list[str]:
    return list(load_dataset_config(dataset_config_name, dataset_name, class_mode)["class_names"])


def get_dataset_num_classes(*, dataset_config_name: str | None = None, dataset_name: str | None = None, class_mode: str | None = None) -> int:
    return int(load_dataset_config(dataset_config_name, dataset_name, class_mode)["num_classes"])


def get_dataset_input_channels(*, dataset_config_name: str | None = None, dataset_name: str | None = None, class_mode: str | None = None) -> int:
    return int(load_dataset_config(dataset_config_name, dataset_name, class_mode)["input_channels"])


def get_dataset_band_order(*, dataset_config_name: str | None = None, dataset_name: str | None = None, class_mode: str | None = None) -> list[str]:
    return list(load_dataset_config(dataset_config_name, dataset_name, class_mode).get("band_order", []))


def get_dataset_vis_channels(*, dataset_config_name: str | None = None, dataset_name: str | None = None, class_mode: str | None = None) -> tuple[int, int, int]:
    channels = load_dataset_config(dataset_config_name, dataset_name, class_mode).get("default_vis_channels", [0, 1, 2])
    return tuple(int(x) for x in channels)


def _normalize_mapping(config: dict[str, Any], key: str, color_keys: bool = False) -> None:
    mapping = config.get(key)
    if mapping is None:
        return
    normalized = {}
    for raw_key, value in mapping.items():
        if color_keys:
            normalized[str(raw_key)] = int(value)
        else:
            normalized[int(raw_key)] = int(value)
    config[key] = normalized
