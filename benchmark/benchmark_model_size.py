"""Report parameter counts and output shape."""

from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.model_registry import get_model
from data_pipeline.constants import NUM_CLASSES
from data_pipeline.dataset_registry import load_dataset_config
from utils.csv_utils import append_row_csv
from utils.logging_utils import append_history, log_script_error, log_script_start
from utils.manifest_utils import write_manifest
from utils.experiment_config import apply_env_overrides, load_experiment_config, select_models


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--model-id")
    p.add_argument("--model-kwargs")
    p.add_argument("--experiment-config")
    p.add_argument("--dataset-name")
    p.add_argument("--dataset-config")
    p.add_argument("--class-mode")
    p.add_argument("--result-name")
    p.add_argument("--input-channels", type=int)
    p.add_argument("--num-classes", type=int)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--output-dir")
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


def main():
    args = parse_args()
    log_script_start("benchmark_model_size.py", args)
    try:
        model_kwargs = parse_model_kwargs(args.model_kwargs)
        if args.experiment_config:
            exp = apply_env_overrides(load_experiment_config(args.experiment_config))
            model_entry = select_models(exp, args.model_id or args.model)[0]
            args.model = args.model or model_entry["model"]
            args.model_id = args.model_id or model_entry["model_id"]
            model_kwargs = model_kwargs or model_entry.get("model_kwargs", {})
            pretrained = model_entry.get("pretrained")
            if pretrained is None:
                pretrained = exp["training"].get("pretrained", args.pretrained)
            args.pretrained = bool(pretrained)
            args.dataset_config = args.dataset_config or exp["dataset"]["dataset_config"]
            args.result_name = args.result_name or exp["dataset"]["result_name"]
            args.height = args.height if args.height != 512 else int(exp["training"].get("height", args.height))
            args.width = args.width if args.width != 512 else int(exp["training"].get("width", args.width))
        if not args.model:
            raise ValueError("--model is required unless --experiment-config with --model-id is provided")
        args.model_id = args.model_id or args.model
        legacy_default_paths = not args.dataset_config and not args.dataset_name and not args.class_mode and not args.result_name
        dataset_config = load_dataset_config(args.dataset_config, args.dataset_name or "weedsgalore", args.class_mode)
        args.dataset_config = dataset_config["dataset_config_name"]
        args.dataset_name = dataset_config["dataset_name"]
        args.class_mode = dataset_config.get("class_mode")
        args.result_name = args.result_name or ("official_3class" if legacy_default_paths else dataset_config["result_name"])
        args.num_classes = args.num_classes if args.num_classes is not None else int(dataset_config["num_classes"])
        args.input_channels = args.input_channels if args.input_channels is not None else int(dataset_config["input_channels"])
        args.output_dir = args.output_dir or f"results/{args.result_name}/model_info"
        model = get_model(args.model, args.num_classes, args.input_channels, args.pretrained, model_kwargs=model_kwargs).cpu().eval()
        params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        dummy = torch.randn(1, args.input_channels, args.height, args.width)
        with torch.no_grad():
            out = model(dummy)
        expected = (1, args.num_classes, args.height, args.width)
        row = {
            "model": args.model_id,
            "base_model": args.model,
            "model_id": args.model_id,
            "model_kwargs": json.dumps(model_kwargs, sort_keys=True),
            "dataset_config_name": args.dataset_config,
            "dataset_name": args.dataset_name,
            "class_mode": args.class_mode,
            "result_name": args.result_name,
            "parameters": params,
            "trainable_parameters": trainable,
            "estimated_size_mb": round(params * 4 / (1024**2), 3),
            "input_shape": tuple(dummy.shape),
            "output_shape": tuple(out.shape),
            "correct_logits_shape": tuple(out.shape) == expected,
        }
        out_csv = PROJECT_ROOT / args.output_dir / "model_size.csv"
        append_row_csv(out_csv, row)
        write_manifest(
            PROJECT_ROOT / args.output_dir / "manifests" / f"{args.model}_{args.height}x{args.width}.json",
            {
                "script": "benchmark_model_size.py",
                "dataset_config_name": args.dataset_config,
                "dataset_name": args.dataset_name,
                "class_mode": args.class_mode,
                "result_name": args.result_name,
                "dataset_config": dataset_config,
                "model": args.model,
                "model_id": args.model_id,
                "model_kwargs": model_kwargs,
                "num_classes": args.num_classes,
                "class_names": dataset_config.get("class_names", []),
                "input_channels": args.input_channels,
                "band_order": dataset_config.get("band_order", []),
                "height": args.height,
                "width": args.width,
                "device": "cpu",
                "output_dir": args.output_dir,
                "summary": row,
            },
        )
        append_history(f"benchmark_model_size.py wrote {out_csv} for {args.model}; input={tuple(dummy.shape)}")
        print(row)
    except Exception as exc:
        log_script_error("benchmark_model_size.py", exc)
        raise


if __name__ == "__main__":
    main()
