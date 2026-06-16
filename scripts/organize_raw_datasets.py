#!/usr/bin/env python
"""Organize official raw dataset downloads into the project data layout.

Raw downloads stay under data_raw/. This script writes normalized
train/val/test folders under data/ so the existing dataset loader can use them.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEEDMAP_BANDS = ("R", "G", "B", "RE", "NIR")
WEEDMAP_TRAINVAL_ORTHOS = ("000", "001", "002", "004")
WEEDMAP_TEST_ORTHOS = ("003",)
WEEDMAP_COLORS = {
    (0, 0, 0): 0,
    (0, 255, 0): 1,
    (255, 0, 0): 2,
}
PHENOBENCH_OFFICIAL_LABELS = {
    0: "background",
    1: "crop",
    2: "weed",
    3: "partial_crop",
    4: "partial_weed",
}
WEEDSGALORE_BANDS = ("R", "G", "B", "RE", "NIR")
WEEDSGALORE_OFFICIAL_LABELS = {
    0: "background",
    1: "crop",
    2: "amaranth",
    3: "barnyard_grass",
    4: "quickweed",
    5: "weed_other",
}
CROPANDWEED_SOURCE_VARIANT = "CropOrWeed2"
CROPANDWEED_SOURCE_TO_PROJECT = {
    2: 0,  # background / unmapped vegetation in official mapped masks
    0: 1,  # crop
    1: 2,  # weed
}


@dataclass(frozen=True)
class WeedMapSample:
    ortho: str
    frame: str
    mask_key: str
    band_keys: dict[str, str]


@dataclass(frozen=True)
class PhenoBenchPair:
    stem: str
    image_key: str
    mask_key: str


@dataclass(frozen=True)
class WeedsGaloreSample:
    stem: str
    mask_key: str
    band_keys: dict[str, str]


@dataclass(frozen=True)
class CropAndWeedPair:
    stem: str
    image_path: Path
    mask_path: Path


class PathSource:
    def __init__(self, root: Path) -> None:
        self.root = root

    def read_bytes(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def copy_to(self, key: str, dest: Path) -> None:
        shutil.copy2(self.root / key, dest)

    def names(self) -> list[str]:
        return [
            str(path.relative_to(self.root)).replace("\\", "/")
            for path in self.root.rglob("*")
            if path.is_file() and "__MACOSX" not in path.parts
        ]


class ZipSource:
    def __init__(self, zip_path: Path, include_nested_weedmap_zips: bool = False) -> None:
        self.zip_path = zip_path
        self._archives: list[zipfile.ZipFile] = []
        self._entry_map: dict[str, tuple[zipfile.ZipFile, str]] = {}
        self._add_archive(zipfile.ZipFile(zip_path), prefix="")
        if include_nested_weedmap_zips:
            self._add_weedmap_nested_archives()

    def close(self) -> None:
        for archive in self._archives:
            archive.close()

    def names(self) -> list[str]:
        return sorted(self._entry_map)

    def read_bytes(self, key: str) -> bytes:
        archive, inner = self._entry_map[key]
        return archive.read(inner)

    def copy_to(self, key: str, dest: Path) -> None:
        dest.write_bytes(self.read_bytes(key))

    def _add_archive(self, archive: zipfile.ZipFile, prefix: str) -> None:
        self._archives.append(archive)
        for name in archive.namelist():
            if name.endswith("/"):
                continue
            if "__MACOSX/" in name or name.endswith(".DS_Store"):
                continue
            canonical = f"{prefix}{name}".strip("/")
            self._entry_map.setdefault(canonical, (archive, name))

    def _add_weedmap_nested_archives(self) -> None:
        nested_names = [
            name for name in self.names()
            if name.startswith("Tiles/RedEdge/") and name.endswith(".zip")
        ]
        for nested_name in nested_names:
            data = self.read_bytes(nested_name)
            nested_archive = zipfile.ZipFile(io.BytesIO(data))
            self._archives.append(nested_archive)
            for inner in nested_archive.namelist():
                if inner.endswith("/"):
                    continue
                if "__MACOSX/" in inner or inner.endswith(".DS_Store"):
                    continue
                canonical = _canonical_weedmap_zip_member(inner)
                if canonical is not None:
                    self._entry_map.setdefault(canonical, (nested_archive, inner))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Organize raw agricultural segmentation datasets.")
    parser.add_argument("dataset", choices=["weedmap", "phenobench", "weedsgalore", "cropandweed"])
    parser.add_argument("--raw-root", required=True, help="Raw downloaded dataset folder under data_raw/.")
    parser.add_argument("--out", required=True, help="Prepared dataset output folder under data/.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true", help="Delete and recreate the output folder.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect and print actions without writing files.")
    parser.add_argument("--link-images", action="store_true", help="Symlink filesystem images instead of copying them when supported.")
    parser.add_argument(
        "--cropandweed-mapping-file",
        help="Optional audit CSV. The default 3-class converter uses the official CropOrWeed2 mapped variant.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_root = _resolve_path(args.raw_root)
    out = _resolve_path(args.out)
    if args.dataset == "weedmap":
        organize_weedmap(raw_root, out, args)
    elif args.dataset == "phenobench":
        organize_phenobench(raw_root, out, args)
    elif args.dataset == "weedsgalore":
        organize_weedsgalore(raw_root, out, args)
    else:
        organize_cropandweed(raw_root, out, args)


def organize_weedmap(raw_root: Path, out: Path, args: argparse.Namespace) -> None:
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw WeedMap folder not found: {raw_root}")
    _prepare_output(out, args.overwrite, args.dry_run)

    source, rededge_prefix = _open_weedmap_source(raw_root)
    try:
        samples = _collect_weedmap_samples(source.names(), rededge_prefix)
        trainval = [s for s in samples if s.ortho in WEEDMAP_TRAINVAL_ORTHOS]
        test = [s for s in samples if s.ortho in WEEDMAP_TEST_ORTHOS]
        train, val = _split_deterministically(trainval, args.val_fraction, args.seed)
        split_map = {"train": train, "val": val, "test": test}
        _print_split_counts("WeedMap", split_map)

        if args.dry_run:
            return

        _make_split_dirs(out)
        for split, split_samples in split_map.items():
            for sample in split_samples:
                _write_weedmap_sample(source, sample, out, split)
        _write_manifest(
            out,
            {
                "dataset": "weedmap",
                "source": str(raw_root),
                "bands": list(WEEDMAP_BANDS),
                "label_mapping": {"0,0,0": 0, "0,255,0": 1, "255,0,0": 2},
                "split_policy": {
                    "train_val_orthos": list(WEEDMAP_TRAINVAL_ORTHOS),
                    "test_orthos": list(WEEDMAP_TEST_ORTHOS),
                    "val_fraction": args.val_fraction,
                    "seed": args.seed,
                },
                "split_counts": {split: len(items) for split, items in split_map.items()},
            },
        )
    finally:
        if isinstance(source, ZipSource):
            source.close()


def organize_phenobench(raw_root: Path, out: Path, args: argparse.Namespace) -> None:
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw PhenoBench folder not found: {raw_root}")
    _prepare_output(out, args.overwrite, args.dry_run)

    source, prefix = _open_phenobench_source(raw_root)
    try:
        train_pairs = _collect_phenobench_pairs(source.names(), prefix, "train")
        official_val_pairs = _collect_phenobench_pairs(source.names(), prefix, "val")
        train, val = _split_deterministically(train_pairs, args.val_fraction, args.seed)
        split_map = {"train": train, "val": val, "test": official_val_pairs}
        _print_split_counts("PhenoBench", split_map)

        if args.dry_run:
            return

        _make_split_dirs(out)
        for split, split_pairs in split_map.items():
            for pair in split_pairs:
                _copy_phenobench_pair(source, pair, out, split)
        _write_manifest(
            out,
            {
                "dataset": "phenobench",
                "source": str(raw_root),
                "official_labels": PHENOBENCH_OFFICIAL_LABELS,
                "prepared_masks": "official_5class_ids_0_to_4",
                "phenobench_3class_mapping": {0: 0, 1: 1, 2: 2, 3: 1, 4: 2},
                "split_policy": {
                    "project_train": "official train split subset",
                    "project_val": "held-out official train subset",
                    "project_test": "official val split because official test has no public masks",
                    "val_fraction": args.val_fraction,
                    "seed": args.seed,
                },
                "split_counts": {split: len(items) for split, items in split_map.items()},
            },
        )
    finally:
        if isinstance(source, ZipSource):
            source.close()


def organize_weedsgalore(raw_root: Path, out: Path, args: argparse.Namespace) -> None:
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw WeedsGalore folder not found: {raw_root}")
    _prepare_output(out, args.overwrite, args.dry_run)

    source, prefix = _open_weedsgalore_source(raw_root)
    try:
        name_set = set(source.names())
        split_map: dict[str, list[WeedsGaloreSample]] = {}
        for split in ("train", "val", "test"):
            stems = _read_weedsgalore_split(source, prefix, split)
            split_map[split] = _collect_weedsgalore_samples(name_set, prefix, stems)
        _print_split_counts("WeedsGalore", split_map)

        if args.dry_run:
            return

        _make_split_dirs(out)
        for split, samples in split_map.items():
            for sample in samples:
                _write_weedsgalore_sample(source, sample, out, split)
        _write_manifest(
            out,
            {
                "dataset": "weedsgalore",
                "source": str(raw_root),
                "bands": list(WEEDSGALORE_BANDS),
                "official_labels": WEEDSGALORE_OFFICIAL_LABELS,
                "prepared_masks": "official_6class_ids_0_to_5",
                "weedsgalore_3class_mapping": {0: 0, 1: 1, 2: 2, 3: 2, 4: 2, 5: 2},
                "split_policy": {
                    "strategy": "official splits/{train,val,test}.txt stems",
                },
                "split_counts": {split: len(items) for split, items in split_map.items()},
            },
        )
    finally:
        if isinstance(source, ZipSource):
            source.close()


def organize_cropandweed(raw_root: Path, out: Path, args: argparse.Namespace) -> None:
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw CropAndWeed folder not found: {raw_root}")
    if args.cropandweed_mapping_file:
        mapping_file = _resolve_path(args.cropandweed_mapping_file)
        if not mapping_file.exists():
            raise FileNotFoundError(f"CropAndWeed mapping file not found: {mapping_file}")
    _prepare_output(out, args.overwrite, args.dry_run)
    pairs = _collect_cropandweed_pairs(raw_root)
    train, val, test = _split_train_val_test(pairs, args.val_fraction, args.test_fraction, args.seed)
    split_map = {"train": train, "val": val, "test": test}
    _print_split_counts("CropAndWeed", split_map)

    if args.dry_run:
        return

    _make_split_dirs(out)
    for split, split_pairs in split_map.items():
        for pair in split_pairs:
            _copy_cropandweed_pair(pair, out, split, link_images=args.link_images)
    _write_manifest(
        out,
        {
            "dataset": "cropandweed",
            "source": str(raw_root),
            "source_variant": CROPANDWEED_SOURCE_VARIANT,
            "source_to_project_label_mapping": CROPANDWEED_SOURCE_TO_PROJECT,
            "project_labels": {0: "background", 1: "crop", 2: "weed"},
            "split_policy": {
                "strategy": "deterministic random split over official CropOrWeed2 mask stems",
                "val_fraction": args.val_fraction,
                "test_fraction": args.test_fraction,
                "seed": args.seed,
            },
            "split_counts": {split: len(items) for split, items in split_map.items()},
        },
    )


def _open_weedmap_source(raw_root: Path) -> tuple[PathSource | ZipSource, str]:
    rededge = _find_rededge_root(raw_root)
    if rededge is not None:
        return PathSource(rededge.parent.parent), "Tiles/RedEdge"
    zip_path = _find_named_zip(raw_root, "Tiles.zip")
    if zip_path is None:
        raise FileNotFoundError(
            f"Could not find extracted Tiles/RedEdge or Tiles.zip under {raw_root}."
        )
    return ZipSource(zip_path, include_nested_weedmap_zips=True), "Tiles/RedEdge"


def _open_phenobench_source(raw_root: Path) -> tuple[PathSource | ZipSource, str]:
    extracted = _find_phenobench_root(raw_root)
    if extracted is not None:
        return PathSource(extracted.parent), extracted.name
    zip_path = _find_named_zip(raw_root, "phenobench.zip") or _find_named_zip(raw_root, "PhenoBench-v110.zip")
    if zip_path is None and raw_root.is_file() and raw_root.suffix.lower() == ".zip":
        zip_path = raw_root
    if zip_path is None:
        raise FileNotFoundError(f"Could not find phenobench.zip or extracted phenobench/ under {raw_root}.")
    source = ZipSource(zip_path)
    prefixes = sorted({name.split("/")[0] for name in source.names() if "/" in name})
    matches = [p for p in prefixes if p.lower() == "phenobench"]
    if not matches:
        source.close()
        raise RuntimeError(f"Could not find top-level phenobench/ folder in {zip_path}.")
    return source, matches[0]


def _open_weedsgalore_source(raw_root: Path) -> tuple[PathSource | ZipSource, str]:
    extracted = _find_weedsgalore_root(raw_root)
    if extracted is not None:
        return PathSource(extracted.parent), extracted.name
    zip_path = _find_named_zip(raw_root, "weedsgalore-dataset.zip")
    if zip_path is None and raw_root.is_file() and raw_root.suffix.lower() == ".zip":
        zip_path = raw_root
    if zip_path is None:
        raise FileNotFoundError(
            f"Could not find weedsgalore-dataset.zip or extracted weedsgalore-dataset/ under {raw_root}."
        )
    source = ZipSource(zip_path)
    prefixes = sorted({name.split("/")[0] for name in source.names() if "/" in name})
    if "weedsgalore-dataset" not in prefixes:
        source.close()
        raise RuntimeError(f"Could not find top-level weedsgalore-dataset/ folder in {zip_path}.")
    return source, "weedsgalore-dataset"


def _find_weedsgalore_root(raw_root: Path) -> Path | None:
    candidates = []
    if raw_root.name == "weedsgalore-dataset":
        candidates.append(raw_root)
    candidates.extend(path for path in raw_root.rglob("weedsgalore-dataset") if path.is_dir())
    for path in candidates:
        if (path / "splits" / "train.txt").exists():
            return path
    return None


def _read_weedsgalore_split(source: PathSource | ZipSource, prefix: str, split: str) -> list[str]:
    key = f"{prefix}/splits/{split}.txt"
    try:
        data = source.read_bytes(key)
    except (KeyError, FileNotFoundError) as exc:
        raise FileNotFoundError(f"Missing WeedsGalore split file: {key}") from exc
    stems = [line.strip() for line in data.decode("utf-8").splitlines() if line.strip()]
    if not stems:
        raise RuntimeError(f"WeedsGalore split '{split}' is empty: {key}")
    return stems


def _collect_weedsgalore_samples(
    name_set: set[str], prefix: str, stems: Iterable[str]
) -> list[WeedsGaloreSample]:
    samples: list[WeedsGaloreSample] = []
    for stem in stems:
        date = stem.rsplit("_", 1)[0]
        mask_key = f"{prefix}/{date}/semantics/{stem}.png"
        if mask_key not in name_set:
            raise FileNotFoundError(f"WeedsGalore semantics mask not found: {mask_key}")
        band_keys = {
            band: f"{prefix}/{date}/images/{stem}_{band}.png" for band in WEEDSGALORE_BANDS
        }
        missing = [band for band, key in band_keys.items() if key not in name_set]
        if missing:
            raise FileNotFoundError(f"WeedsGalore sample {stem} is missing bands: {missing}")
        samples.append(WeedsGaloreSample(stem=stem, mask_key=mask_key, band_keys=band_keys))
    if not samples:
        raise RuntimeError("No WeedsGalore samples collected from split file.")
    return samples


def _write_weedsgalore_sample(
    source: PathSource | ZipSource, sample: WeedsGaloreSample, out: Path, split: str
) -> None:
    images_dir = out / split / "images"
    masks_dir = out / split / "masks"
    for band in WEEDSGALORE_BANDS:
        source.copy_to(sample.band_keys[band], images_dir / f"{sample.stem}_{band}.png")
    source.copy_to(sample.mask_key, masks_dir / f"{sample.stem}.png")


def _find_rededge_root(raw_root: Path) -> Path | None:
    candidates = []
    if raw_root.name == "RedEdge" and (raw_root / "000").exists():
        candidates.append(raw_root)
    candidates.extend(path for path in raw_root.rglob("RedEdge") if (path / "000").exists())
    for path in candidates:
        if (path / "000" / "tile").exists() and (path / "003" / "groundtruth").exists():
            return path
    return None


def _find_phenobench_root(raw_root: Path) -> Path | None:
    candidates = []
    if raw_root.name.lower() == "phenobench":
        candidates.append(raw_root)
    candidates.extend(
        path for path in raw_root.rglob("*") if path.is_dir() and path.name.lower() == "phenobench"
    )
    for path in candidates:
        has_images = (path / "train" / "images").exists()
        has_masks = (path / "train" / "semantics").exists() or (path / "train" / "masks").exists()
        if has_images and has_masks:
            return path
    return None


def _find_named_zip(raw_root: Path, name: str) -> Path | None:
    if raw_root.is_file() and raw_root.name.lower() == name.lower():
        return raw_root
    matches = sorted(path for path in raw_root.rglob("*.zip") if path.name.lower() == name.lower())
    return matches[0] if matches else None


def _collect_weedmap_samples(names: Iterable[str], rededge_prefix: str) -> list[WeedMapSample]:
    name_set = set(names)
    pattern = re.compile(
        rf"^{re.escape(rededge_prefix)}/(?P<ortho>\d{{3}})/groundtruth/"
        rf"(?P=ortho)_(?P<frame>frame\d+)_GroundTruth_color\.png$"
    )
    samples: list[WeedMapSample] = []
    for name in sorted(name_set):
        match = pattern.match(name)
        if not match:
            continue
        ortho = match.group("ortho")
        frame = match.group("frame")
        band_keys = {
            band: f"{rededge_prefix}/{ortho}/tile/{band}/{frame}.png"
            for band in WEEDMAP_BANDS
        }
        missing = [band for band, key in band_keys.items() if key not in name_set]
        if missing:
            raise FileNotFoundError(f"WeedMap sample {ortho}/{frame} is missing bands: {missing}")
        samples.append(WeedMapSample(ortho=ortho, frame=frame, mask_key=name, band_keys=band_keys))
    if not samples:
        raise RuntimeError("No WeedMap RedEdge samples found. Expected GroundTruth_color masks under Tiles/RedEdge.")
    return samples


def _phenobench_mask_prefix(name_set: set[str], prefix: str, split: str) -> str:
    """PhenoBench v1.10 stores semantic class masks under semantics/; older layouts used masks/."""
    for folder in ("semantics", "masks"):
        candidate = f"{prefix}/{split}/{folder}/"
        if any(name.startswith(candidate) for name in name_set):
            return candidate
    raise FileNotFoundError(
        f"No semantics/ or masks/ folder for PhenoBench split '{split}' under {prefix}/."
    )


def _collect_phenobench_pairs(names: Iterable[str], prefix: str, split: str) -> list[PhenoBenchPair]:
    name_set = set(names)
    image_prefix = f"{prefix}/{split}/images/"
    mask_prefix = _phenobench_mask_prefix(name_set, prefix, split)
    pairs: list[PhenoBenchPair] = []
    for image_key in sorted(name for name in name_set if name.startswith(image_prefix) and _is_image_file(name)):
        stem = Path(image_key).stem
        candidates = [
            f"{mask_prefix}{stem}.png",
            f"{mask_prefix}{stem}.tif",
            f"{mask_prefix}{stem}.tiff",
        ]
        matches = [candidate for candidate in candidates if candidate in name_set]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly one PhenoBench mask for {image_key}, found {len(matches)}."
            )
        pairs.append(PhenoBenchPair(stem=stem, image_key=image_key, mask_key=matches[0]))
    if not pairs:
        raise RuntimeError(f"No PhenoBench image/mask pairs found for split '{split}'.")
    return pairs


def _collect_cropandweed_pairs(raw_root: Path) -> list[CropAndWeedPair]:
    data_root = raw_root / "data" if (raw_root / "data").exists() else raw_root
    images_dir = data_root / "images"
    masks_dir = data_root / "labelIds" / CROPANDWEED_SOURCE_VARIANT
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing CropAndWeed images directory: {images_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(
            f"Missing CropAndWeed masks directory: {masks_dir}. "
            f"Run the official setup/map_dataset.py so labelIds/{CROPANDWEED_SOURCE_VARIANT} exists."
        )

    image_by_stem: dict[str, Path] = {}
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if image_path.stem in image_by_stem:
                raise RuntimeError(f"Duplicate CropAndWeed image stem: {image_path.stem}")
            image_by_stem[image_path.stem] = image_path

    pairs: list[CropAndWeedPair] = []
    for mask_path in sorted(masks_dir.glob("*.png")):
        image_path = image_by_stem.get(mask_path.stem)
        if image_path is None:
            raise FileNotFoundError(f"CropAndWeed mask has no matching image: {mask_path}")
        pairs.append(CropAndWeedPair(stem=mask_path.stem, image_path=image_path, mask_path=mask_path))
    if not pairs:
        raise RuntimeError(f"No CropAndWeed pairs found in {masks_dir}")
    return pairs


def _write_weedmap_sample(source: PathSource | ZipSource, sample: WeedMapSample, out: Path, split: str) -> None:
    stem = f"weedmap_rededge_{sample.ortho}_{sample.frame}"
    images_dir = out / split / "images"
    masks_dir = out / split / "masks"
    for band in WEEDMAP_BANDS:
        dest = images_dir / f"{stem}_{band}.png"
        source.copy_to(sample.band_keys[band], dest)
    mask = _weedmap_color_mask_to_ids(source.read_bytes(sample.mask_key), sample.mask_key)
    Image.fromarray(mask.astype(np.uint8)).save(masks_dir / f"{stem}.png")


def _copy_phenobench_pair(source: PathSource | ZipSource, pair: PhenoBenchPair, out: Path, split: str) -> None:
    image_suffix = Path(pair.image_key).suffix.lower()
    mask_suffix = Path(pair.mask_key).suffix.lower()
    source.copy_to(pair.image_key, out / split / "images" / f"{pair.stem}{image_suffix}")
    source.copy_to(pair.mask_key, out / split / "masks" / f"{pair.stem}{mask_suffix}")


def _copy_cropandweed_pair(pair: CropAndWeedPair, out: Path, split: str, link_images: bool = False) -> None:
    dest_image = out / split / "images" / pair.image_path.name
    if link_images:
        dest_image.symlink_to(pair.image_path.resolve())
    else:
        shutil.copy2(pair.image_path, dest_image)
    mask = np.asarray(Image.open(pair.mask_path))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mapped = np.full(mask.shape, 255, dtype=np.uint8)
    known = np.zeros(mask.shape, dtype=bool)
    for source_id, project_id in CROPANDWEED_SOURCE_TO_PROJECT.items():
        hits = mask == int(source_id)
        mapped[hits] = int(project_id)
        known |= hits
    if not bool(known.all()):
        unknown = np.unique(mask[~known]).astype(int).tolist()
        raise ValueError(f"Unexpected CropAndWeed mask values in {pair.mask_path}: {unknown}")
    Image.fromarray(mapped).save(out / split / "masks" / f"{pair.stem}.png")


def _weedmap_color_mask_to_ids(data: bytes, key: str) -> np.ndarray:
    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    mask = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    known = np.zeros(rgb.shape[:2], dtype=bool)
    for color, class_id in WEEDMAP_COLORS.items():
        hits = np.all(rgb == np.asarray(color, dtype=np.uint8), axis=-1)
        mask[hits] = class_id
        known |= hits
    if not bool(known.all()):
        unknown = np.unique(rgb[~known].reshape(-1, 3), axis=0)[:20].tolist()
        raise ValueError(f"Unknown WeedMap mask colors in {key}: {unknown}")
    return mask


def _split_deterministically(items: list, val_fraction: float, seed: int) -> tuple[list, list]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1.")
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_fraction))) if len(shuffled) > 1 else 0
    val = sorted(shuffled[:val_count], key=lambda x: getattr(x, "stem", getattr(x, "frame", "")))
    train = sorted(shuffled[val_count:], key=lambda x: getattr(x, "stem", getattr(x, "frame", "")))
    return train, val


def _split_train_val_test(items: list, val_fraction: float, test_fraction: float, seed: int) -> tuple[list, list, list]:
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1.")
    if not 0.0 <= test_fraction < 1.0:
        raise ValueError("--test-fraction must be between 0 and 1.")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("--val-fraction + --test-fraction must be less than 1.")
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, int(round(len(shuffled) * test_fraction))) if test_fraction > 0 and len(shuffled) > 1 else 0
    val_count = max(1, int(round(len(shuffled) * val_fraction))) if val_fraction > 0 and len(shuffled) > 1 else 0
    test = shuffled[:test_count]
    val = shuffled[test_count:test_count + val_count]
    train = shuffled[test_count + val_count:]
    sort_key = lambda x: getattr(x, "stem", getattr(x, "frame", ""))
    return sorted(train, key=sort_key), sorted(val, key=sort_key), sorted(test, key=sort_key)


def _prepare_output(out: Path, overwrite: bool, dry_run: bool) -> None:
    _assert_safe_output(out)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {out}. Use --overwrite to recreate it.")
        if not dry_run:
            shutil.rmtree(out)


def _make_split_dirs(out: Path) -> None:
    for split in ("train", "val", "test"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "masks").mkdir(parents=True, exist_ok=True)


def _write_manifest(out: Path, manifest: dict) -> None:
    manifest_path = out / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")


def _print_split_counts(name: str, split_map: dict[str, list]) -> None:
    print(f"{name} prepared split plan:")
    for split, items in split_map.items():
        print(f"  {split}: {len(items)} samples")


def _canonical_weedmap_zip_member(name: str) -> str | None:
    clean = name.strip("/")
    if clean.startswith("Tiles/RedEdge/"):
        return clean
    if clean.startswith("RedEdge/"):
        return f"Tiles/{clean}"
    first = clean.split("/", 1)[0]
    if first in set(WEEDMAP_TRAINVAL_ORTHOS) | set(WEEDMAP_TEST_ORTHOS):
        return f"Tiles/RedEdge/{clean}"
    return None


def _is_image_file(name: str) -> bool:
    return Path(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _assert_safe_output(out: Path) -> None:
    resolved = out.resolve()
    blocked = {PROJECT_ROOT.resolve(), (PROJECT_ROOT / "data").resolve(), (PROJECT_ROOT / "data_raw").resolve()}
    if resolved in blocked:
        raise ValueError(f"Refusing to use unsafe output path: {out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
