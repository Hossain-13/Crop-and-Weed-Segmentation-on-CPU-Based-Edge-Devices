"""Evaluate YAML experiment models by model_id.

This complements evaluate_all_models.py for experiment configs where the
checkpoint directory name is a model_id and the build model may need kwargs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.csv_utils import append_row_csv
from utils.experiment_config import apply_env_overrides, load_experiment_config, select_models
from utils.logging_utils import append_history


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-config", required=True)
    p.add_argument("--models", help="Comma-separated model_id or base model names from the YAML.")
    p.add_argument("--result-name")
    p.add_argument("--checkpoint-root")
    p.add_argument("--checkpoint-selection", default="best", choices=["best", "last", "none"])
    p.add_argument("--mode", default="both", choices=["accuracy", "latency", "both"])
    p.add_argument("--accuracy-device", default="cuda", choices=["cpu", "cuda", "dml"])
    p.add_argument("--latency-device", default="cpu", choices=["cpu", "cuda", "dml"])
    p.add_argument("--cuda-device", type=int, default=0)
    p.add_argument("--split", default="test")
    p.add_argument("--height", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    p.add_argument(
        "--allow-no-checkpoint",
        action="store_true",
        help="Allow checkpoint-selection=none. Intended only for smoke tests, not thesis results.",
    )
    p.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--status-output")
    return p.parse_args()


def _model_kwargs_arg(model_kwargs: dict) -> list[str]:
    if not model_kwargs:
        return []
    return ["--model-kwargs", json.dumps(model_kwargs, sort_keys=True)]


def _checkpoint_path(root: Path, model_id: str, selection: str) -> Path | None:
    if selection == "none":
        return None
    return root / model_id / f"{selection}.pth"


def _run(cmd: list[str]) -> int:
    print("=" * 100)
    print("RUN:", " ".join(cmd))
    print("=" * 100)
    return subprocess.run(cmd, cwd=PROJECT_ROOT).returncode


def _status_row(config: dict, model: dict, step: str, status: str, detail: str) -> dict:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment_name": config["experiment_name"],
        "dataset_config": config["dataset"]["dataset_config"],
        "result_name": config["dataset"]["result_name"],
        "model": model["model"],
        "model_id": model["model_id"],
        "step": step,
        "status": status,
        "detail": detail,
    }


def main() -> None:
    args = parse_args()
    config = apply_env_overrides(load_experiment_config(args.experiment_config))
    if args.checkpoint_selection == "none" and not (args.allow_no_checkpoint or args.dry_run):
        raise SystemExit(
            "--checkpoint-selection none is disabled by default because it creates unfine-tuned metrics. "
            "Use --dry-run to validate commands or --allow-no-checkpoint for an explicit smoke test."
        )
    if args.result_name:
        config["dataset"]["result_name"] = args.result_name
    if args.height is not None:
        config["training"]["height"] = args.height
    if args.width is not None:
        config["training"]["width"] = args.width

    dataset_config = config["dataset"]["dataset_config"]
    result_name = config["dataset"]["result_name"]
    height = int(config["training"]["height"])
    width = int(config["training"]["width"])
    checkpoint_root = Path(args.checkpoint_root or f"checkpoints/{result_name}")
    if not checkpoint_root.is_absolute():
        checkpoint_root = PROJECT_ROOT / checkpoint_root
    status_output = Path(args.status_output or f"results/{result_name}/summary/evaluate_from_config_status.csv")
    if not status_output.is_absolute():
        status_output = PROJECT_ROOT / status_output

    modes = ["accuracy", "latency"] if args.mode == "both" else [args.mode]
    models = select_models(config, args.models)
    failures: list[str] = []

    print(f"Experiment: {config['experiment_name']}")
    print(f"Dataset: {dataset_config}")
    print(f"Result: {result_name}")
    print(f"Models: {', '.join(m['model_id'] for m in models)}")
    print(f"Checkpoint root: {checkpoint_root}")
    print(f"Size: {height}x{width}, threads={args.threads}")
    print()

    for model in models:
        model_id = model["model_id"]
        checkpoint = _checkpoint_path(checkpoint_root, model_id, args.checkpoint_selection)
        if checkpoint is not None and not checkpoint.exists():
            detail = f"missing checkpoint: {checkpoint}"
            print(f"[WARN] {model_id}: {detail}")
            append_row_csv(status_output, _status_row(config, model, "checkpoint", "missing", detail))
            failures.append(f"{model_id}:checkpoint")
            if not args.continue_on_error:
                raise SystemExit(1)
            continue

        common = [
            "--model",
            model["model"],
            "--model-id",
            model_id,
            "--dataset-config",
            dataset_config,
            "--result-name",
            result_name,
            "--height",
            str(height),
            "--width",
            str(width),
            "--threads",
            str(args.threads),
            "--batch-size",
            str(args.batch_size),
            *_model_kwargs_arg(model.get("model_kwargs") or {}),
        ]
        if checkpoint is not None:
            common.extend(["--checkpoint", str(checkpoint)])

        for mode in modes:
            if mode == "accuracy":
                cmd = [
                    sys.executable,
                    "benchmark/evaluate_accuracy.py",
                    *common,
                    "--device",
                    args.accuracy_device,
                    "--cuda-device",
                    str(args.cuda_device),
                    "--split",
                    args.split,
                ]
            else:
                cmd = [
                    sys.executable,
                    "benchmark/benchmark_latency_cpu.py",
                    *common,
                    "--device",
                    args.latency_device,
                    "--warmup",
                    str(args.warmup),
                    "--runs",
                    str(args.runs),
                ]

            append_history(f"evaluate_from_config.py starting {mode} for {model_id}")
            if args.dry_run:
                print("=" * 100)
                print("DRY RUN:", " ".join(cmd))
                print("=" * 100)
                code = 0
            else:
                code = _run(cmd)
            status = "ok" if code == 0 else "failed"
            detail = f"exit_code={code}"
            append_row_csv(status_output, _status_row(config, model, mode, status, detail))
            append_history(f"evaluate_from_config.py {status} {mode} for {model_id}: {detail}")
            if code != 0:
                failures.append(f"{model_id}:{mode}")
                if not args.continue_on_error:
                    raise SystemExit(code)

    if failures:
        print(f"Completed with failures: {failures}")
        raise SystemExit(1)
    print("All requested experiment models evaluated successfully.")


if __name__ == "__main__":
    main()
