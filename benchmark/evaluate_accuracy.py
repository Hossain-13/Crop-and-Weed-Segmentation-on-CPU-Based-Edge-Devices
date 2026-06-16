"""Evaluate segmentation accuracy on a dataset split."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.agri_dataset import AgriSegmentationDataset
from data_pipeline.augmentations import build_transforms
from data_pipeline.constants import (
    CLASS_SCHEMA,
    CLASS_NAMES,
    DEFAULT_VIS_CHANNELS,
    IGNORE_INDEX,
    INPUT_CHANNELS,
    NUM_CLASSES,
    WEED_CLASS_INDICES,
    parse_class_names,
    parse_indices,
)
from data_pipeline.dataset_registry import load_dataset_config
from data_pipeline.stats import load_dataset_stats
from models.model_registry import get_model, resolve_model_name
from utils.csv_utils import append_row_csv
from utils.device_utils import describe_device, get_device
from utils.evaluation_engine import evaluate_model
from utils.logging_utils import append_history, log_script_error, log_script_start
from utils.manifest_utils import write_manifest
from utils.model_utils import load_checkpoint
from utils.visualization import parse_vis_channels


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate one segmentation model.")
    p.add_argument("--model", required=True)
    p.add_argument("--model-id")
    p.add_argument("--model-kwargs")
    p.add_argument("--data-root", default="data")
    p.add_argument("--dataset-name")
    p.add_argument("--dataset-config")
    p.add_argument("--class-mode")
    p.add_argument("--result-name")
    p.add_argument("--split", default="test")
    p.add_argument("--input-channels", type=int)
    p.add_argument("--num-classes", type=int)
    p.add_argument("--class-names")
    p.add_argument("--normalization-mode")
    p.add_argument("--height", type=int, default=608)
    p.add_argument("--width", type=int, default=608)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--checkpoint")
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--output-dir")
    p.add_argument("--save-predictions", action="store_true")
    p.add_argument("--save-visual-comparisons", action="store_true")
    p.add_argument("--vis-channels")
    p.add_argument("--weed-class-indices")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "dml"])
    p.add_argument("--cuda-device", type=int, default=0)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--max-batches", type=int)
    p.add_argument(
        "--logit-biases",
        help="Comma-separated per-class logit biases added before argmax, e.g. '0,0,-0.5'.",
    )
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--amp-dtype", default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=False)
    return p.parse_args()


def parse_model_kwargs(value: str | None) -> dict:
    if not value:
        return {}
    parsed = yaml.safe_load(value)
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError("--model-kwargs must parse to a mapping")
    return parsed


def parse_logit_biases(value: str | None, num_classes: int) -> tuple[float, ...] | None:
    if not value:
        return None
    biases = tuple(float(x.strip()) for x in value.split(",") if x.strip())
    if len(biases) != num_classes:
        raise ValueError(f"--logit-biases expected {num_classes} values, got {len(biases)}: {biases}")
    return biases


def resolve_data_root(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_git_commit() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def save_eval_manifest(path: Path, args, class_names: list[str], summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "script": "evaluate_accuracy.py",
        "model": args.model,
        "checkpoint": args.checkpoint,
        "data_root": args.data_root,
        "dataset_name": args.dataset_name,
        "class_schema": CLASS_SCHEMA,
        "split": args.split,
        "num_classes": args.num_classes,
        "class_names": class_names,
        "input_channels": args.input_channels,
        "height": args.height,
        "width": args.width,
        "device": args.device,
        "cuda_device": args.cuda_device,
        "tta": args.tta,
        "amp": args.amp,
        "amp_dtype": args.amp_dtype if args.amp else None,
        "logit_biases": args.logit_biases,
        "save_predictions": args.save_predictions,
        "save_visual_comparisons": args.save_visual_comparisons,
        "summary": summary,
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    log_script_start("evaluate_accuracy.py", args)
    try:
        args.model = resolve_model_name(args.model)
        args.model_id = args.model_id or args.model
        args.model_kwargs = parse_model_kwargs(args.model_kwargs)
        legacy_default_paths = not args.dataset_config and not args.dataset_name and not args.class_mode and not args.result_name
        dataset_config = load_dataset_config(
            dataset_config_name=args.dataset_config,
            dataset_name=args.dataset_name or "weedsgalore",
            class_mode=args.class_mode,
        )
        args.dataset_config = dataset_config["dataset_config_name"]
        args.dataset_name = dataset_config["dataset_name"]
        args.class_mode = dataset_config.get("class_mode")
        args.result_name = args.result_name or ("official_3class" if legacy_default_paths else dataset_config["result_name"])
        args.num_classes = args.num_classes if args.num_classes is not None else int(dataset_config["num_classes"])
        args.input_channels = args.input_channels if args.input_channels is not None else int(dataset_config["input_channels"])
        args.class_names = args.class_names or ",".join(dataset_config["class_names"])
        args.logit_biases = parse_logit_biases(args.logit_biases, args.num_classes)
        args.output_dir = args.output_dir or f"results/{args.result_name}/accuracy"
        torch.set_num_threads(args.threads)
        class_names = parse_class_names(args.class_names, args.num_classes)
        weed_class_indices = parse_indices(args.weed_class_indices, dataset_config.get("weed_class_indices", WEED_CLASS_INDICES))
        vis_channels = parse_vis_channels(
            args.vis_channels or ",".join(str(x) for x in dataset_config.get("default_vis_channels", DEFAULT_VIS_CHANNELS)),
            args.input_channels,
        )
        data_root = resolve_data_root(args.data_root)
        if args.device == "cuda":
            torch.cuda.set_device(args.cuda_device)
        device = get_device(args.device)
        append_history(f"evaluate_accuracy.py selected device: {args.device} ({describe_device(args.device)})")
        if args.device == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
        if args.amp is None:
            args.amp = args.device == "cuda"
        if args.device != "cuda" and args.amp:
            append_history(f"AMP requested on {args.device}; disabling because AMP is CUDA-only in this pipeline.")
            args.amp = False

        stats = load_dataset_stats(
            data_root,
            dataset_name=args.dataset_name,
            split="train",
            num_classes=args.num_classes,
            input_channels=args.input_channels,
            compute_if_missing=True,
            dataset_config_name=args.dataset_config,
            dataset_config=dataset_config,
        )
        val_tf = build_transforms(
            args.height,
            args.width,
            mean=stats["mean"][: args.input_channels],
            std=stats["std"][: args.input_channels],
            train=False,
        )
        dataset = AgriSegmentationDataset(
            data_root,
            split=args.split,
            height=args.height,
            width=args.width,
            input_channels=args.input_channels,
            dataset_name=args.dataset_name,
            transform=val_tf,
            num_classes=args.num_classes,
            ignore_index=int(dataset_config.get("ignore_index", IGNORE_INDEX)),
            mask_remap=None,
            dataset_config_name=args.dataset_config,
            dataset_config=dataset_config,
            normalization_mode=args.normalization_mode,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=args.device == "cuda",
        )
        model = get_model(
            args.model,
            args.num_classes,
            args.input_channels,
            pretrained=args.pretrained,
            model_kwargs=args.model_kwargs,
        ).to(device).eval()
        if args.channels_last and args.device == "cuda":
            model = model.to(memory_format=torch.channels_last)
        if args.checkpoint:
            load_checkpoint(model, args.checkpoint, "cpu")
            model.to(device)
        else:
            print("WARNING: no checkpoint provided; results will not reflect agricultural fine-tuning.")
            append_history(f"evaluate_accuracy.py warning: no checkpoint for {args.model}")

        summary, _, _ = evaluate_model(
            model=model,
            loader=loader,
            device=device,
            num_classes=args.num_classes,
            class_names=class_names,
            output_dir=PROJECT_ROOT / args.output_dir,
            model_name=args.model_id,
            split=args.split,
            height=args.height,
            width=args.width,
            save_predictions=args.save_predictions,
            save_visual_comparisons=args.save_visual_comparisons,
            input_channels=args.input_channels,
            vis_channels=vis_channels,
            weed_class_indices=weed_class_indices,
            max_batches=args.max_batches,
            tta=args.tta,
            use_amp=args.amp,
            amp_dtype=args.amp_dtype,
            channels_last=args.channels_last and args.device == "cuda",
            logit_biases=args.logit_biases,
        )
        summary["class_schema"] = args.dataset_config
        summary["base_model"] = args.model
        summary["model_kwargs"] = json.dumps(args.model_kwargs, sort_keys=True)
        summary["dataset_config_name"] = args.dataset_config
        summary["dataset_name"] = args.dataset_name
        summary["class_mode"] = args.class_mode
        summary["result_name"] = args.result_name
        summary["num_classes"] = args.num_classes
        summary["class_names"] = ",".join(class_names)
        summary_csv = PROJECT_ROOT / args.output_dir / "accuracy_summary.csv"
        append_row_csv(summary_csv, summary)

        manifest_path = PROJECT_ROOT / args.output_dir / "manifests" / f"{args.model_id}_{args.split}_{args.height}x{args.width}.json"
        save_eval_manifest(manifest_path, args, class_names, summary)
        write_manifest(
            manifest_path,
            {
                "script": "evaluate_accuracy.py",
                "dataset_config_name": args.dataset_config,
                "dataset_name": args.dataset_name,
                "class_mode": args.class_mode,
                "result_name": args.result_name,
                "dataset_config": dataset_config,
                "model": args.model,
                "model_id": args.model_id,
                "model_kwargs": args.model_kwargs,
                "logit_biases": args.logit_biases,
                "checkpoint": args.checkpoint,
                "num_classes": args.num_classes,
                "class_names": class_names,
                "weed_class_indices": weed_class_indices,
                "input_channels": args.input_channels,
                "band_order": dataset_config.get("band_order", []),
                "height": args.height,
                "width": args.width,
                "device": args.device,
                "output_dir": args.output_dir,
                "summary": summary,
            },
        )

        append_history(f"evaluate_accuracy.py wrote {summary_csv} for {args.model}")
        append_history(f"evaluate_accuracy.py wrote manifest {manifest_path}")
        print(summary)
    except Exception as exc:
        log_script_error("evaluate_accuracy.py", exc)
        raise


if __name__ == "__main__":
    main()
