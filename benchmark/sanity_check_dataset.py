"""Quick dataset loader sanity check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.agri_dataset import AgriSegmentationDataset
from data_pipeline.dataset_registry import load_dataset_config
from utils.logging_utils import append_history, log_script_start
from utils.visualization import mask_to_color, parse_vis_channels, tensor_image_to_pil


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--dataset-name", default="weedsgalore")
    p.add_argument("--dataset-config")
    p.add_argument("--class-mode")
    p.add_argument("--split", default="test")
    p.add_argument("--input-channels", type=int)
    p.add_argument("--num-classes", type=int)
    p.add_argument("--output-result-name", help="Where to save sanity visuals under results/. Defaults to dataset config result_name.")
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    return p.parse_args()


def main():
    args = parse_args()
    log_script_start("sanity_check_dataset.py", args)
    dataset_config = load_dataset_config(args.dataset_config, args.dataset_name, args.class_mode)
    args.dataset_config = dataset_config["dataset_config_name"]
    args.dataset_name = dataset_config["dataset_name"]
    args.class_mode = dataset_config.get("class_mode")
    args.input_channels = args.input_channels if args.input_channels is not None else int(dataset_config["input_channels"])
    args.num_classes = args.num_classes if args.num_classes is not None else int(dataset_config["num_classes"])
    root = PROJECT_ROOT / args.data_root if not Path(args.data_root).is_absolute() else Path(args.data_root)
    ds = AgriSegmentationDataset(
        root,
        args.split,
        args.height,
        args.width,
        args.input_channels,
        args.dataset_name,
        num_classes=args.num_classes,
        mask_remap=None,
        dataset_config_name=args.dataset_config,
        dataset_config=dataset_config,
    )
    image, mask, filename = ds[0]
    raw_image, raw_mask = ds.get_raw(0)
    mask_values = torch.unique(mask).tolist()
    valid = ((mask >= 0) & (mask < args.num_classes)) | (mask == int(dataset_config.get("ignore_index", 255)))
    if not bool(valid.all()):
        bad = torch.unique(mask[~valid]).tolist()
        raise ValueError(f"Invalid labels after loading {filename}: {bad}")
    msg = (
        f"Dataset OK\n"
        f"  dataset_config_name={args.dataset_config}\n"
        f"  dataset_name={args.dataset_name}\n"
        f"  class_mode={args.class_mode}\n"
        f"  result_name={dataset_config['result_name']}\n"
        f"  split={args.split}\n"
        f"  samples={len(ds)}\n"
        f"  class_names={dataset_config['class_names']}\n"
        f"  input_channels={args.input_channels}\n"
        f"  band_order={dataset_config.get('band_order')}\n"
        f"  normalization_mode={dataset_config.get('normalization_mode')}\n"
        f"  first={filename}\n"
        f"  image={tuple(image.shape)} dtype={image.dtype} range=({float(image.min()):.4f},{float(image.max()):.4f})\n"
        f"  raw_image_shape={raw_image.shape} raw_range=({float(np.min(raw_image)):.4f},{float(np.max(raw_image)):.4f})\n"
        f"  mask={tuple(mask.shape)} dtype={mask.dtype} values={mask_values}\n"
        f"  raw_mask_shape={raw_mask.shape} raw_values={np.unique(raw_mask).astype(int).tolist()}\n"
        f"  first_5_samples={[ds.samples[i]['filename'] for i in range(min(5, len(ds.samples)))]}"
    )
    print(msg)
    vis_channels = parse_vis_channels(dataset_config.get("default_vis_channels", [0, 1, 2]), args.input_channels)
    output_result_name = args.output_result_name or dataset_config["result_name"]
    sample_dir = PROJECT_ROOT / "results" / output_result_name / "dataset_sanity"
    sample_dir.mkdir(parents=True, exist_ok=True)
    pil_image = tensor_image_to_pil(image, args.input_channels, vis_channels)
    mask_image = mask_to_color(mask.numpy(), class_names=dataset_config["class_names"], weed_class_indices=dataset_config.get("weed_class_indices"))
    canvas = Image.new("RGB", (pil_image.width + mask_image.width, max(pil_image.height, mask_image.height)), (255, 255, 255))
    canvas.paste(pil_image, (0, 0))
    canvas.paste(mask_image, (pil_image.width, 0))
    canvas.save(sample_dir / f"{args.split}_{Path(str(filename)).stem}_sanity.png")
    append_history(f"sanity_check_dataset.py {msg}")


if __name__ == "__main__":
    main()
