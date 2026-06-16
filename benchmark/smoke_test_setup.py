"""Preflight smoke tests for environment, dataset, model forward, and optional one-batch training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.agri_dataset import AgriSegmentationDataset
from data_pipeline.constants import IGNORE_INDEX, NUM_CLASSES
from models.model_registry import get_model
from utils.logging_utils import append_history, log_script_error, log_script_start
from utils.system_info import collect_system_info


def parse_args():
    p = argparse.ArgumentParser(description="Run quick setup checks before real training or benchmarking.")
    p.add_argument("--model", default="lraspp_mobilenetv3_large")
    p.add_argument("--data-root", default="data")
    p.add_argument("--dataset-name", default="weedsgalore")
    p.add_argument("--input-channels", type=int, default=5)
    p.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--train-step", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    log_script_start("smoke_test_setup.py", args)
    try:
        torch.set_num_threads(args.threads)
        data_root = Path(args.data_root)
        if not data_root.is_absolute():
            data_root = PROJECT_ROOT / data_root
        info = collect_system_info()
        print(f"Python/PyTorch OK | torch={info['torch_version']} | CPU={info['cpu_model']} | RAM={info['ram_gb']} GB")

        datasets = {}
        for split in tqdm(["train", "val", "test"], desc="Checking dataset splits", unit="split"):
            ds = AgriSegmentationDataset(data_root, split, args.height, args.width, args.input_channels, args.dataset_name)
            image, mask, filename = ds[0]
            print(f"{split}: {len(ds)} samples | first={filename} | image={tuple(image.shape)} | mask={tuple(mask.shape)} | mask_values={torch.unique(mask).tolist()}")
            datasets[split] = ds

        model = get_model(args.model, args.num_classes, args.input_channels, pretrained=False).cpu().eval()
        loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=False, num_workers=0)
        images, masks, _ = next(iter(loader))
        with torch.no_grad():
            logits = model(images)
        expected = (images.shape[0], args.num_classes, args.height, args.width)
        if tuple(logits.shape) != expected:
            raise RuntimeError(f"Forward shape check failed: got {tuple(logits.shape)}, expected {expected}")
        print(f"Model forward OK: {args.model} produced logits {tuple(logits.shape)}")

        if args.train_step:
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
            bar = tqdm([(images, masks)], desc="One-batch train step", unit="batch")
            for batch_images, batch_masks in bar:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch_images), batch_masks)
                loss.backward()
                optimizer.step()
                bar.set_postfix(loss=f"{loss.item():.4f}")
            print("One-batch train step OK")

        append_history(f"smoke_test_setup.py passed for {args.model}; input=({args.input_channels},{args.height},{args.width})")
        print("Smoke test passed.")
    except Exception as exc:
        log_script_error("smoke_test_setup.py", exc)
        raise


if __name__ == "__main__":
    main()
