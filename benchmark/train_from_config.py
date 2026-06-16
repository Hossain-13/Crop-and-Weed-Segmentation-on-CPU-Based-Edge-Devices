"""Train models from a YAML experiment config with safe batch fallback."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.experiment_config import apply_env_overrides, load_experiment_config, select_models
from utils.logging_utils import append_history, log_script_error, log_script_start


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train one YAML-defined experiment.")
    p.add_argument("--experiment-config", required=True)
    p.add_argument("--models", help="Comma-separated model_id or model names to run from the YAML.")
    p.add_argument("--result-name")
    p.add_argument("--epochs", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _bool_arg(name: str, value: bool) -> list[str]:
    return [f"--{name}" if value else f"--no-{name}"]


def _comma_value(value) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(x) for x in value)
    return str(value)


def _checkpoint_epoch(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        ckpt = torch.load(path, map_location="cpu")
        return int(ckpt.get("epoch", 0))
    except Exception:
        return None


def _model_is_complete(model_dir: Path, target_epochs: int) -> tuple[bool, str]:
    completion = model_dir / "training_complete.json"
    if completion.exists():
        try:
            data = json.loads(completion.read_text(encoding="utf-8"))
            final_epoch = int(data.get("final_epoch", 0))
            saved_target = int(data.get("target_epochs", 0))
            early_stopped = bool(data.get("early_stopped", False))
            last_path = Path(data.get("checkpoint_last") or model_dir / "last.pth")
            best_path = Path(data.get("checkpoint_best") or model_dir / "best.pth")
            if not last_path.is_absolute():
                last_path = PROJECT_ROOT / last_path
            if not best_path.is_absolute():
                best_path = PROJECT_ROOT / best_path
            has_checkpoints = last_path.exists() and best_path.exists()
            final_epoch_valid = 1 <= final_epoch <= target_epochs
            target_matches = saved_target == target_epochs
            complete_by_epoch = final_epoch == target_epochs or early_stopped
            if data.get("completed") and has_checkpoints and final_epoch_valid and target_matches and complete_by_epoch:
                return True, f"completion marker final_epoch={final_epoch}, target_epochs={saved_target}, early_stopped={early_stopped}"
        except Exception as exc:
            append_history(f"WARNING: could not read {completion}: {exc}")
    last_epoch = _checkpoint_epoch(model_dir / "last.pth")
    if last_epoch is not None and last_epoch >= target_epochs:
        return True, f"last.pth epoch={last_epoch}/{target_epochs}"
    return False, ""


def _run_and_log(cmd: list[str], log_file: Path) -> int:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", encoding="utf-8") as log:
        log.write("=" * 100 + "\n")
        log.write("RUN: " + " ".join(cmd) + "\n")
        log.write("=" * 100 + "\n")
        log.flush()
        process = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        return process.wait()


def _require_cuda_if_requested(config: dict) -> None:
    training = config["training"]
    if str(training.get("device", "")).lower() != "cuda":
        return
    if torch.cuda.is_available():
        return
    cuda_version = torch.version.cuda or "None"
    message = (
        "This experiment requests device=cuda, but the current Python environment "
        "cannot use CUDA.\n"
        f"  python: {sys.executable}\n"
        f"  torch: {torch.__version__}\n"
        f"  torch.version.cuda: {cuda_version}\n"
        "Use the CUDA environment, for example:\n"
        "  conda activate cpu-agri-seg-cuda\n"
        "  python benchmark/train_from_config.py --experiment-config <config.yaml>\n"
        "or:\n"
        "  mamba run -n cpu-agri-seg-cuda python benchmark/train_from_config.py --experiment-config <config.yaml>"
    )
    raise RuntimeError(message)


def _base_train_args(config: dict, result_name: str, output_dir: str, checkpoint_dir: str) -> list[str]:
    dataset = config["dataset"]
    training = config["training"]
    args = [
        "--dataset-config",
        dataset["dataset_config"],
        "--result-name",
        result_name,
        "--device",
        str(training["device"]),
        "--cuda-device",
        str(training["cuda_device"]),
        "--epochs",
        str(training["epochs"]),
        "--patience",
        str(training["patience"]),
        "--height",
        str(training["height"]),
        "--width",
        str(training["width"]),
        "--effective-batch-size",
        str(config["safe_sweep"]["effective_batch_size"]),
        "--num-workers",
        str(training["num_workers"]),
        "--threads",
        str(training["threads"]),
        "--lr",
        str(training["lr"]),
        "--encoder-lr",
        str(training["encoder_lr"]),
        "--weight-decay",
        str(training["weight_decay"]),
        "--scheduler",
        str(training["scheduler"]),
        "--warmup-epochs",
        str(training["warmup_epochs"]),
        "--freeze-encoder-epochs",
        str(training["freeze_encoder_epochs"]),
        "--loss",
        str(training["loss"]),
        "--label-smoothing",
        str(training["label_smoothing"]),
        "--focal-weight",
        str(training["focal_weight"]),
        "--grad-clip",
        str(training["grad_clip"]),
        "--save-best-metric",
        str(training["save_best_metric"]),
        "--min-delta",
        str(training["min_delta"]),
        "--class-weight-clip-max",
        str(training["class_weight_clip_max"]),
        "--foreground-sampler-max-weight",
        str(training["foreground_sampler_max_weight"]),
        "--repeat-factor",
        str(training["repeat_factor"]),
        "--ema-decay",
        str(training["ema_decay"]),
        "--output-dir",
        output_dir,
        "--checkpoint-dir",
        checkpoint_dir,
        *_bool_arg("foreground-sampler", bool(training["foreground_sampler"])),
        *_bool_arg("augment", bool(training["augment"])),
        *_bool_arg("ema", bool(training["ema"])),
        *_bool_arg("amp", bool(training["amp"])),
        "--amp-dtype",
        str(training["amp_dtype"]),
        *_bool_arg("channels-last", bool(training["channels_last"])),
        *_bool_arg("torch-compile", bool(training["torch_compile"])),
    ]
    if training.get("class_weights") is not None:
        args.extend(["--class-weights", _comma_value(training["class_weights"])])
    if training.get("sampler_class_indices") is not None:
        args.extend(["--sampler-class-indices", _comma_value(training["sampler_class_indices"])])
    if training.get("strict_augment"):
        args.append("--strict-augment")
    if training.get("max_train_batches") is not None:
        args.extend(["--max-train-batches", str(training["max_train_batches"])])
    if training.get("max_val_batches") is not None:
        args.extend(["--max-val-batches", str(training["max_val_batches"])])
    return args


def main() -> None:
    args = parse_args()
    log_script_start("train_from_config.py", args)
    try:
        config = apply_env_overrides(load_experiment_config(args.experiment_config))
        if args.result_name:
            config["dataset"]["result_name"] = args.result_name
        if args.epochs is not None:
            config["training"]["epochs"] = args.epochs
        if args.height is not None:
            config["training"]["height"] = args.height
        if args.width is not None:
            config["training"]["width"] = args.width
        if not args.dry_run:
            _require_cuda_if_requested(config)

        result_name = config["dataset"]["result_name"]
        output_dir = f"results/{result_name}/training"
        checkpoint_dir = f"checkpoints/{result_name}"
        run_log_dir = PROJECT_ROOT / "results" / result_name / "run_logs"
        batch_sizes = [int(x) for x in config["safe_sweep"]["batch_sizes"]]
        target_epochs = int(config["training"]["epochs"])
        models = select_models(config, args.models)

        print(f"Experiment: {config['experiment_name']}")
        print(f"Config: {config['config_path']}")
        print(f"Dataset: {config['dataset']['dataset_config']} -> result_name={result_name}")
        print(f"Models: {', '.join(m['model_id'] for m in models)}")
        print(f"Batch fallback: {batch_sizes}")
        print(f"Epochs: {target_epochs}")
        print()

        failures = []
        base_args = _base_train_args(config, result_name, output_dir, checkpoint_dir)
        for model_entry in models:
            model = model_entry["model"]
            model_id = model_entry["model_id"]
            model_dir = PROJECT_ROOT / checkpoint_dir / model_id
            if config["safe_sweep"]["skip_done"]:
                done, reason = _model_is_complete(model_dir, target_epochs)
                if done:
                    print("=" * 80)
                    print(f"Skipping {model_id}: {reason}")
                    continue

            success = False
            for batch_size in batch_sizes:
                cmd = [
                    sys.executable,
                    "benchmark/train_model.py",
                    "--model",
                    model,
                    "--model-id",
                    model_id,
                    "--batch-size",
                    str(batch_size),
                    *base_args,
                ]
                pretrained = model_entry.get("pretrained")
                if pretrained is None:
                    pretrained = config["training"]["pretrained"]
                cmd.extend(_bool_arg("pretrained", bool(pretrained)))
                model_kwargs = model_entry.get("model_kwargs") or {}
                if model_kwargs:
                    cmd.extend(["--model-kwargs", json.dumps(model_kwargs, sort_keys=True)])
                last_ckpt = model_dir / "last.pth"
                if config["safe_sweep"]["resume_last"] and last_ckpt.exists():
                    cmd.extend(["--resume", str(last_ckpt)])
                else:
                    init_weights = model_entry.get("init_weights")
                    if init_weights:
                        cmd.extend(["--init-weights", str(init_weights)])

                log_file = run_log_dir / f"{model_id}_bs{batch_size}.log"
                print("=" * 80)
                print(f"Training {model_id} with batch_size={batch_size}")
                print(" ".join(cmd))
                if args.dry_run:
                    success = True
                    break
                status = _run_and_log(cmd, log_file)
                if status == 0:
                    success = True
                    break
                if status in {130, 143}:
                    print(f"Interrupted during {model_id}; rerun the same YAML command to resume from last.pth.")
                    raise SystemExit(status)
                print(f"Failed {model_id} with batch_size={batch_size}, status={status}; trying smaller batch.")

            if not success:
                failures.append(model_id)
                if config["safe_sweep"]["stop_on_failure"]:
                    raise SystemExit(f"Stopping after {model_id} failed all batch sizes.")

        if failures:
            print(f"Completed with failures: {failures}")
            raise SystemExit(1)
        print("YAML experiment training complete.")
    except Exception as exc:
        log_script_error("train_from_config.py", exc)
        raise


if __name__ == "__main__":
    main()
