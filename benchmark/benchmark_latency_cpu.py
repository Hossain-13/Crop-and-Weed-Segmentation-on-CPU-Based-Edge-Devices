"""CPU latency benchmark with raw per-run CSV output."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.model_registry import get_model
from data_pipeline.constants import NUM_CLASSES
from data_pipeline.dataset_registry import load_dataset_config
from utils.csv_utils import append_row_csv, write_rows_csv
from utils.logging_utils import append_history, log_script_error, log_script_start
from utils.manifest_utils import write_manifest
from utils.model_utils import load_checkpoint
from utils.system_info import collect_system_info


def parse_args():
    p = argparse.ArgumentParser(
        description="CPU-only latency benchmark for thesis inference reproducibility."
    )
    p.add_argument("--model", required=True)
    p.add_argument("--model-id")
    p.add_argument("--model-kwargs")
    p.add_argument("--dataset-name")
    p.add_argument("--dataset-config")
    p.add_argument("--class-mode")
    p.add_argument("--result-name")
    p.add_argument("--input-channels", type=int)
    p.add_argument("--num-classes", type=int)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--interop-threads", type=int, help="PyTorch interop threads (can only be set once per process).")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "dml"],
                   help="Device for benchmark. Default cpu. Non-cpu devices will issue warnings.")
    p.add_argument("--output-dir")
    p.add_argument("--save-raw", action=argparse.BooleanOptionalAction, default=True)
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


def percentiles(values):
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{p}_ms": float(np.percentile(arr, p)) for p in (90, 95, 99)}


def get_git_commit() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def save_latency_manifest(path: Path, args, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "script": "benchmark_latency_cpu.py",
        "model": args.model,
        "checkpoint": args.checkpoint,
        "dataset_config_name": getattr(args, "dataset_config", None),
        "dataset_name": getattr(args, "dataset_name", None),
        "class_mode": getattr(args, "class_mode", None),
        "result_name": getattr(args, "result_name", None),
        "device": args.device,
        "input_channels": args.input_channels,
        "num_classes": args.num_classes,
        "height": args.height,
        "width": args.width,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "interop_threads": args.interop_threads,
        "warmup": args.warmup,
        "runs": args.runs,
        "repeat": args.repeat,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "summary": summary,
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    log_script_start("benchmark_latency_cpu.py", args)
    try:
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
        args.output_dir = args.output_dir or f"results/{args.result_name}/latency"
        # Device selection and validation
        if args.device.lower() != "cpu":
            append_history(
                f"WARNING: benchmark_latency_cpu.py intended for CPU-only results; "
                f"device={args.device} will not be reported as final thesis CPU benchmark."
            )
            print(f"[WARNING] This script is for CPU-only benchmarking (thesis final results).")
            print(f"[WARNING] Device={args.device} requested. Results will NOT be used for official CPU inference metrics.")
        
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is not available.")
            device = torch.device("cuda")
        elif args.device.lower() == "dml":
            try:
                import torch_directml
                device = torch_directml.device()
            except ImportError as e:
                raise ImportError("torch-directml is not installed.") from e
        else:
            device = torch.device("cpu")
        
        # Thread configuration
        torch.set_num_threads(args.threads)
        if args.interop_threads:
            try:
                torch.set_num_interop_threads(args.interop_threads)
                append_history(f"Set interop_threads={args.interop_threads}")
            except RuntimeError as e:
                append_history(f"WARNING: Could not set interop_threads={args.interop_threads}: {e}")
        else:
            try:
                torch.set_num_interop_threads(args.threads)
            except RuntimeError:
                pass
        
        # Model loading
        model = get_model(
            args.model,
            args.num_classes,
            args.input_channels,
            args.pretrained,
            model_kwargs=args.model_kwargs,
        ).to(device).eval()
        if args.checkpoint:
            load_checkpoint(model, args.checkpoint, args.device)
        
        # Benchmark
        x = torch.randn(args.batch_size, args.input_channels, args.height, args.width, device=device)
        print(f"Benchmarking {args.model} on {device} with input {tuple(x.shape)}")
        print(f"Threads: {args.threads}, Warmup: {args.warmup}, Runs: {args.runs}")
        
        with torch.no_grad():
            for _ in range(args.warmup):
                _ = model(x)
            
            latencies = []
            for run_idx in range(args.runs):
                start = time.perf_counter()
                _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                latencies.append(elapsed_ms)
                if (run_idx + 1) % 10 == 0:
                    print(f"run {run_idx + 1}/{args.runs}: {elapsed_ms:.3f} ms")
        
        mean_ms = statistics.mean(latencies)
        fps_mean = 1000.0 * args.batch_size / mean_ms
        fps_median = 1000.0 * args.batch_size / statistics.median(latencies)
        
        summary = {
            "model": args.model_id,
            "base_model": args.model,
            "model_kwargs": json.dumps(args.model_kwargs, sort_keys=True),
            "dataset_config_name": args.dataset_config,
            "dataset_name": args.dataset_name,
            "class_mode": args.class_mode,
            "result_name": args.result_name,
            "device": str(device),
            "input_shape": f"{args.height}x{args.width}x{args.input_channels}",
            "batch_size": args.batch_size,
            "threads": args.threads,
            "warmup": args.warmup,
            "runs": args.runs,
            "mean_ms": mean_ms,
            "median_ms": statistics.median(latencies),
            "std_ms": statistics.pstdev(latencies) if len(latencies) > 1 else 0.0,
            "min_ms": min(latencies),
            "max_ms": max(latencies),
            "fps_mean": fps_mean,
            "fps_median": fps_median,
            "cpu_model": collect_system_info()["cpu_model"],
        }
        summary.update(percentiles(latencies))
        
        out_dir = PROJECT_ROOT / args.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_csv = out_dir / "latency_summary.csv"
        append_row_csv(summary_csv, summary)
        
        if args.save_raw:
            raw_dir = out_dir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_csv = raw_dir / f"{args.model_id}_{args.height}x{args.width}_{args.threads}threads.csv"
            write_rows_csv(raw_csv, [{"run": i + 1, "latency_ms": v} for i, v in enumerate(latencies)])
        
        print(f"\n[OK] Benchmark complete:")
        print(f"  Mean latency: {mean_ms:.3f} ms")
        print(f"  FPS (mean): {fps_mean:.2f}")
        manifest_path = out_dir / "manifests" / f"{args.model_id}_{args.height}x{args.width}_{args.threads}threads.json"
        save_latency_manifest(manifest_path, args, summary)
        checkpoint_epoch = None
        if args.checkpoint:
            try:
                checkpoint_epoch = torch.load(args.checkpoint, map_location="cpu").get("epoch")
            except Exception:
                checkpoint_epoch = None
        write_manifest(
            manifest_path,
            {
                "script": "benchmark_latency_cpu.py",
                "dataset_config_name": args.dataset_config,
                "dataset_name": args.dataset_name,
                "class_mode": args.class_mode,
                "result_name": args.result_name,
                "dataset_config": dataset_config,
                "model": args.model,
                "model_id": args.model_id,
                "model_kwargs": args.model_kwargs,
                "checkpoint": args.checkpoint,
                "checkpoint_epoch": checkpoint_epoch,
                "num_classes": args.num_classes,
                "class_names": dataset_config.get("class_names", []),
                "weed_class_indices": dataset_config.get("weed_class_indices", []),
                "input_channels": args.input_channels,
                "band_order": dataset_config.get("band_order", []),
                "height": args.height,
                "width": args.width,
                "device": args.device,
                "output_dir": args.output_dir,
                "summary": summary,
            },
        )

        print(f"  FPS (median): {fps_median:.2f}")
        print(f"  Results saved to: {summary_csv}")
        print(f"  Manifest saved to: {manifest_path}")

        append_history(f"benchmark_latency_cpu.py: {args.model} {args.height}x{args.width} mean={mean_ms:.3f}ms fps={fps_mean:.2f}")
        append_history(f"benchmark_latency_cpu.py wrote manifest {manifest_path}")
        
    except Exception as exc:
        log_script_error("benchmark_latency_cpu.py", exc)
        raise


if __name__ == "__main__":
    main()
