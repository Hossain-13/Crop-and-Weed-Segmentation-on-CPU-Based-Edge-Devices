"""Evaluate every model in a registry group."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.model_registry import get_model_group
from data_pipeline.dataset_registry import load_dataset_config
from utils.logging_utils import append_history


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate all models in a model group; unknown args are forwarded.")
    parser.add_argument("--model-group", default="official_cpu")
    parser.add_argument("--models", help="Comma-separated override list.")
    parser.add_argument("--dataset-name")
    parser.add_argument("--dataset-config")
    parser.add_argument("--class-mode")
    parser.add_argument("--result-name")
    parser.add_argument("--checkpoint-root")
    parser.add_argument("--checkpoint-selection", default="best", choices=["best", "last", "none"])
    parser.add_argument(
        "--allow-missing-checkpoint",
        action="store_true",
        help="Run evaluation without a checkpoint when the expected checkpoint is missing.",
    )
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_known_args()


def main():
    args, forwarded = parse_args()
    legacy_default_paths = not args.dataset_config and not args.dataset_name and not args.class_mode and not args.result_name
    dataset_config = load_dataset_config(args.dataset_config, args.dataset_name or "weedsgalore", args.class_mode)
    args.dataset_config = dataset_config["dataset_config_name"]
    args.dataset_name = dataset_config["dataset_name"]
    args.class_mode = dataset_config.get("class_mode")
    args.result_name = args.result_name or ("official_3class" if legacy_default_paths else dataset_config["result_name"])
    args.checkpoint_root = args.checkpoint_root or f"checkpoints/{args.result_name}"
    forwarded = [
        "--dataset-config",
        args.dataset_config,
        "--result-name",
        args.result_name,
        *forwarded,
    ]
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else get_model_group(args.model_group)
    script = PROJECT_ROOT / "benchmark" / "evaluate_accuracy.py"
    failures = []
    has_checkpoint_arg = "--checkpoint" in forwarded
    for model_name in models:
        cmd = [sys.executable, str(script), "--model", model_name, *forwarded]
        if not has_checkpoint_arg and args.checkpoint_selection != "none":
            ckpt = PROJECT_ROOT / args.checkpoint_root / model_name / f"{args.checkpoint_selection}.pth"
            if ckpt.exists():
                cmd.extend(["--checkpoint", str(ckpt)])
            elif not args.allow_missing_checkpoint:
                message = f"Missing checkpoint for {model_name}: {ckpt}"
                print(message)
                failures.append(model_name)
                append_history(f"evaluate_all_models.py skipped {model_name}: {message}")
                if not args.continue_on_error:
                    raise SystemExit(1)
                continue
        print("=" * 80)
        print("Evaluating", model_name)
        append_history(f"evaluate_all_models.py starting {model_name}")
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        if result.returncode != 0:
            failures.append(model_name)
            append_history(f"evaluate_all_models.py failed {model_name} with code {result.returncode}")
            if not args.continue_on_error:
                raise SystemExit(result.returncode)
    if failures:
        print(f"Completed with failures: {failures}")
        raise SystemExit(1)
    print("All requested models evaluated successfully.")


if __name__ == "__main__":
    main()
