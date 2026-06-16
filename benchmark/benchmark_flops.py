"""Optional theoretical FLOPs benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.model_registry import get_model
from data_pipeline.constants import NUM_CLASSES
from data_pipeline.dataset_registry import load_dataset_config
from utils.csv_utils import append_row_csv
from utils.logging_utils import append_history, log_script_start
from utils.manifest_utils import write_manifest


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dataset-name")
    p.add_argument("--dataset-config")
    p.add_argument("--class-mode")
    p.add_argument("--result-name")
    p.add_argument("--input-channels", type=int)
    p.add_argument("--num-classes", type=int)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--output-dir")
    return p.parse_args()


def main():
    args = parse_args()
    log_script_start("benchmark_flops.py", args)
    legacy_default_paths = not args.dataset_config and not args.dataset_name and not args.class_mode and not args.result_name
    dataset_config = load_dataset_config(args.dataset_config, args.dataset_name or "weedsgalore", args.class_mode)
    args.dataset_config = dataset_config["dataset_config_name"]
    args.dataset_name = dataset_config["dataset_name"]
    args.class_mode = dataset_config.get("class_mode")
    args.result_name = args.result_name or ("official_3class" if legacy_default_paths else dataset_config["result_name"])
    args.num_classes = args.num_classes if args.num_classes is not None else int(dataset_config["num_classes"])
    args.input_channels = args.input_channels if args.input_channels is not None else int(dataset_config["input_channels"])
    args.output_dir = args.output_dir or f"results/{args.result_name}/model_info"
    model = get_model(args.model, args.num_classes, args.input_channels, pretrained=False).cpu().eval()
    x = torch.randn(1, args.input_channels, args.height, args.width)
    try:
        from thop import profile

        flops, params = profile(model, inputs=(x,), verbose=False)
        backend = "thop"
    except Exception:
        try:
            from fvcore.nn import FlopCountAnalysis

            flops = FlopCountAnalysis(model, x).total()
            params = sum(p.numel() for p in model.parameters())
            backend = "fvcore"
        except Exception as exc:
            print(f"FLOPs skipped: install thop or fvcore. Details: {exc}")
            append_history(f"benchmark_flops.py skipped for {args.model}: no FLOPs backend available")
            return
    out_csv = PROJECT_ROOT / args.output_dir / "flops.csv"
    row = {
        "model": args.model,
        "dataset_config_name": args.dataset_config,
        "dataset_name": args.dataset_name,
        "class_mode": args.class_mode,
        "result_name": args.result_name,
        "input_shape": tuple(x.shape),
        "flops": flops,
        "gflops": flops / 1e9,
        "params": params,
        "backend": backend,
    }
    append_row_csv(out_csv, row)
    write_manifest(
        PROJECT_ROOT / args.output_dir / "manifests" / f"{args.model}_flops_{args.height}x{args.width}.json",
        {
            "script": "benchmark_flops.py",
            "dataset_config_name": args.dataset_config,
            "dataset_name": args.dataset_name,
            "class_mode": args.class_mode,
            "result_name": args.result_name,
            "dataset_config": dataset_config,
            "model": args.model,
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
    append_history(f"benchmark_flops.py wrote {out_csv} for {args.model}")
    print(row)


if __name__ == "__main__":
    main()
