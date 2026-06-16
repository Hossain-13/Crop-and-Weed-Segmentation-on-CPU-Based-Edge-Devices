"""Flexible agricultural semantic segmentation dataset loader."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from data_pipeline.constants import BAND_ORDER, IGNORE_INDEX, NUM_CLASSES, RAW_TO_TRAIN_ID
from data_pipeline.dataset_registry import load_dataset_config
from data_pipeline.transforms import image_to_tensor, mask_to_tensor, resize_image, resize_mask

try:
    import tifffile
except Exception:  # pragma: no cover - optional dependency
    tifffile = None


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}
MASK_FOLDER_OPTIONS = ("masks", "semantics", "label_index")
KNOWN_SPLIT_BANDS = {"R", "G", "B", "RE", "NIR"}


class AgriSegmentationDataset(Dataset):
    """Load image/mask pairs from split folders.

    Expected layout:
        data/weedsgalore/test/images/
        data/weedsgalore/test/masks/

    Also supports data/test/images if the dataset name folder is omitted.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "test",
        height: int | None = 512,
        width: int | None = 512,
        input_channels: int = 5,
        dataset_name: str | None = None,
        transform=None,
        num_classes: int = NUM_CLASSES,
        ignore_index: int = IGNORE_INDEX,
        normalize_raw: bool = True,
        mask_remap: Mapping[int, int] | None = RAW_TO_TRAIN_ID,
        dataset_config_name: str | None = None,
        class_mode: str | None = None,
        dataset_config: dict | None = None,
        normalization_mode: str | None = None,
        strict_label_check: bool = True,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.height = height
        self.width = width
        self.transform = transform
        self.strict_label_check = strict_label_check
        self.dataset_config = dataset_config or load_dataset_config(
            dataset_config_name=dataset_config_name,
            dataset_name=dataset_name or "weedsgalore",
            class_mode=class_mode,
        )
        self.dataset_config_name = str(self.dataset_config["dataset_config_name"])
        self.dataset_name = str(dataset_name or self.dataset_config["dataset_name"])
        self.class_mode = str(self.dataset_config.get("class_mode", ""))
        self.result_name = str(self.dataset_config.get("result_name", self.dataset_config_name))
        self.input_channels = int(input_channels if input_channels is not None else self.dataset_config["input_channels"])
        self.num_classes = int(num_classes if num_classes is not None else self.dataset_config["num_classes"])
        self.class_names = list(self.dataset_config.get("class_names", []))
        self.ignore_index = int(ignore_index if ignore_index is not None else self.dataset_config.get("ignore_index", IGNORE_INDEX))
        self.band_order = [str(x).upper() for x in self.dataset_config.get("band_order", BAND_ORDER)]
        self.image_extensions = {str(x).lower() for x in self.dataset_config.get("image_extensions", IMAGE_EXTENSIONS)}
        self.mask_extensions = {str(x).lower() for x in self.dataset_config.get("mask_extensions", IMAGE_EXTENSIONS)}
        self.mask_mode = str(self.dataset_config.get("mask_mode", "integer")).lower()
        self.color_mapping = self.dataset_config.get("color_mapping")
        self.normalization_mode = normalization_mode or self.dataset_config.get("normalization_mode", "per_image_minmax")
        self.normalize_raw = bool(normalize_raw and self.normalization_mode == "per_image_minmax")
        self.mask_remap = dict(mask_remap) if mask_remap is not None else self.dataset_config.get("label_mapping")
        if self.dataset_config.get("requires_user_label_mapping") and self.mask_remap is None:
            raise ValueError(
                f"Dataset {self.dataset_config_name} requires label_mapping in "
                f"configs/datasets/{self.dataset_config_name}.yaml before training."
            )
        self.split_root = self._resolve_split_root(self.dataset_name)
        self.images_dir = self.split_root / "images"
        self.masks_dir = self._resolve_masks_dir()
        if not self.images_dir.exists() or not self.masks_dir.exists():
            raise FileNotFoundError(f"Expected images/ and masks/ under {self.split_root}")
        self.samples = self._find_samples()
        if not self.samples:
            raise RuntimeError(f"No image/mask pairs found under {self.split_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image, mask, filename = self.get_raw_with_filename(idx)
        if image.shape[2] < self.input_channels:
            raise ValueError(
                f"{filename} has {image.shape[2]} channels, fewer than requested {self.input_channels}."
            )
        image = image[:, :, : self.input_channels]
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]
        elif self.height is not None and self.width is not None:
            image = resize_image(image, self.height, self.width)
            mask = resize_mask(mask, self.height, self.width)
        return image_to_tensor(image), mask_to_tensor(mask), filename

    def get_raw(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        image, mask, _ = self.get_raw_with_filename(idx)
        return image, mask

    def get_mask(self, idx: int) -> np.ndarray:
        """Load only the remapped mask for sampling and sanity checks."""
        return self._load_mask(self.samples[idx]["mask_path"])

    def get_raw_with_filename(self, idx: int) -> tuple[np.ndarray, np.ndarray, str]:
        sample = self.samples[idx]
        image = self._load_image(sample["image_paths"])
        mask = self._load_mask(sample["mask_path"])
        return image, mask, sample["filename"]

    def _resolve_split_root(self, dataset_name: str | None) -> Path:
        if dataset_name:
            named = self.data_root / dataset_name / self.split
            if named.exists():
                return named
            direct_with_name = self.data_root / self.split
            if direct_with_name.exists():
                return direct_with_name
            return named
        direct = self.data_root / self.split
        if direct.exists():
            return direct
        candidates = [p / self.split for p in self.data_root.iterdir() if p.is_dir() and (p / self.split).exists()]
        if len(candidates) == 1:
            return candidates[0]
        raise FileNotFoundError(
            f"Could not resolve split '{self.split}' under {self.data_root}. Use --data-root or --dataset-name."
        )

    def _resolve_masks_dir(self) -> Path:
        for folder in MASK_FOLDER_OPTIONS:
            path = self.split_root / folder
            if path.exists():
                return path
        return self.split_root / "masks"

    def _find_samples(self) -> List[Dict]:
        mask_candidates: dict[str, list[Path]] = {}
        for p in sorted(self.masks_dir.iterdir()):
            if p.suffix.lower() in self.mask_extensions:
                mask_candidates.setdefault(p.stem, []).append(p)
        masks = {}
        for stem, paths in mask_candidates.items():
            if len(paths) > 1:
                rels = ", ".join(str(p.relative_to(self.split_root)) for p in paths)
                raise RuntimeError(f"Multiple candidate masks for sample '{stem}' under {self.split_root}: {rels}")
            masks[stem] = paths[0]

        image_files = [p for p in sorted(self.images_dir.iterdir()) if p.suffix.lower() in self.image_extensions]
        by_stem: dict[str, list[Path]] = {}
        by_base: Dict[str, List[Path]] = {}
        for p in image_files:
            base, band = self._split_band_stem(p.stem)
            if band:
                by_base.setdefault(base, []).append(p)
            else:
                by_stem.setdefault(p.stem, []).append(p)

        image_sample_stems = set(by_stem) | set(by_base)
        missing_masks = sorted(stem for stem in image_sample_stems if stem not in masks)
        if missing_masks:
            preview = ", ".join(missing_masks[:10])
            raise FileNotFoundError(
                f"Missing masks for {len(missing_masks)} image sample(s) under {self.split_root}: {preview}"
            )

        samples = []
        for mask_stem, mask_path in sorted(masks.items()):
            image_paths = by_stem.get(mask_stem)
            if image_paths is None and mask_stem in by_base:
                image_paths = sorted(by_base[mask_stem], key=self._band_sort_key)
            if image_paths:
                if len(image_paths) > 1 and mask_stem not in by_base:
                    rels = ", ".join(str(p.relative_to(self.split_root)) for p in image_paths)
                    raise RuntimeError(f"Multiple candidate images for sample '{mask_stem}': {rels}")
                self._validate_image_paths(mask_stem, image_paths)
                samples.append({"filename": mask_stem, "image_paths": image_paths, "mask_path": mask_path})
            else:
                raise FileNotFoundError(f"Mask {mask_path} has no matching image sample stem '{mask_stem}'.")
        return samples

    def _validate_image_paths(self, stem: str, paths: List[Path]) -> None:
        if len(paths) <= 1:
            return
        found_list = [self._split_band_stem(path.stem)[1] for path in paths]
        found = set(found_list)
        if len(found_list) != len(found):
            raise RuntimeError(f"Duplicate split-band files for sample '{stem}' under {self.images_dir}")
        required = self.band_order[: self.input_channels]
        missing = [band for band in required if band not in found]
        if missing:
            raise FileNotFoundError(
                f"Split-band sample '{stem}' under {self.images_dir} is missing bands {missing}; "
                f"required order is {required}."
            )

    def _load_image(self, paths: List[Path]) -> np.ndarray:
        if len(paths) == 1:
            arr = self._read_array(paths[0])
            if arr.ndim == 2:
                arr = arr[:, :, None]
            elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4, 5) and arr.shape[0] < arr.shape[-1]:
                arr = np.transpose(arr, (1, 2, 0))
            return self._normalize_image(arr) if self.normalize_raw else arr
        bands = [self._read_array(p) for p in paths]
        bands = [b[:, :, 0] if b.ndim == 3 else b for b in bands]
        if self.normalize_raw:
            bands = [self._normalize_band(b) for b in bands]
        return np.stack(bands, axis=-1)

    def _load_mask(self, path: Path) -> np.ndarray:
        arr = self._read_array(path)
        if self.mask_mode == "color":
            mask = self._color_mask_to_labels(arr, path)
        else:
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            mask = arr.astype(np.int64)
        if self.mask_remap is not None:
            remapped = np.full(mask.shape, self.ignore_index, dtype=np.int64)
            remapped[mask == self.ignore_index] = self.ignore_index
            for raw_id, train_id in self.mask_remap.items():
                remapped[mask == int(raw_id)] = int(train_id)
            mask = remapped
        self._validate_mask(mask, path)
        return mask

    def _color_mask_to_labels(self, arr: np.ndarray, path: Path) -> np.ndarray:
        if self.color_mapping is None:
            raise ValueError(
                f"Dataset {self.dataset_config_name} uses mask_mode=color but color_mapping is missing."
            )
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Color mask expected RGB/RGBA array for {path}, got shape {arr.shape}")
        rgb = arr[:, :, :3].astype(np.uint8)
        mask = np.full(rgb.shape[:2], self.ignore_index, dtype=np.int64)
        for color_key, class_id in self.color_mapping.items():
            color = tuple(int(part.strip()) for part in str(color_key).split(","))
            if len(color) != 3:
                raise ValueError(f"Invalid color_mapping key '{color_key}' in {self.dataset_config_name}")
            mask[np.all(rgb == np.asarray(color, dtype=np.uint8), axis=-1)] = int(class_id)
        return mask

    def _validate_mask(self, mask: np.ndarray, path: Path) -> None:
        valid = ((mask >= 0) & (mask < self.num_classes)) | (mask == self.ignore_index)
        if valid.all():
            return
        values = np.unique(mask[~valid]).astype(int).tolist()
        if self.mask_remap is None:
            raise ValueError(
                f"Dataset {self.dataset_config_name} requires label_mapping in "
                f"configs/datasets/{self.dataset_config_name}.yaml before training. "
                f"Invalid labels found in mask {path}: {values}."
            )
        raise ValueError(
            f"Invalid labels found in mask {path}: {values}. "
            f"Check label_mapping in configs/datasets/{self.dataset_config_name}.yaml"
        )

    def _read_array(self, path: Path) -> np.ndarray:
        suffix = path.suffix.lower()
        if suffix == ".npy":
            return np.load(path)
        if suffix in {".tif", ".tiff"} and tifffile is not None:
            return tifffile.imread(path)
        return np.asarray(Image.open(path))

    def _split_band_stem(self, stem: str) -> Tuple[str, str | None]:
        if "_" not in stem:
            return stem, None
        base, band = stem.rsplit("_", 1)
        band = band.upper()
        return (base, band) if band in KNOWN_SPLIT_BANDS or band in self.band_order else (stem, None)

    def _band_sort_key(self, path: Path) -> int:
        _, band = self._split_band_stem(path.stem)
        if band in self.band_order:
            return self.band_order.index(band)
        return len(self.band_order) + sorted(KNOWN_SPLIT_BANDS).index(band) if band in KNOWN_SPLIT_BANDS else 999

    @staticmethod
    def _normalize_band(band: np.ndarray) -> np.ndarray:
        arr = band.astype(np.float32)
        if arr.size == 0:
            return arr
        bmin = float(np.nanmin(arr))
        bmax = float(np.nanmax(arr))
        if bmax > bmin:
            return (arr - bmin) / (bmax - bmin + 1e-8)
        return np.zeros_like(arr, dtype=np.float32)

    @classmethod
    def _normalize_image(cls, image: np.ndarray) -> np.ndarray:
        arr = image.astype(np.float32)
        if arr.ndim == 2:
            return cls._normalize_band(arr)[:, :, None]
        if arr.shape[2] == 1:
            return cls._normalize_band(arr[:, :, 0])[:, :, None]
        if arr.shape[2] > 3:
            channels = [cls._normalize_band(arr[:, :, idx]) for idx in range(arr.shape[2])]
            return np.stack(channels, axis=-1)
        if arr.max(initial=0) > 1.0:
            max_value = np.iinfo(image.dtype).max if np.issubdtype(image.dtype, np.integer) else 255.0
            arr = arr / float(max_value)
        return arr.astype(np.float32)


MultiDatasetSegmentationDataset = AgriSegmentationDataset
