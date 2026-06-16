"""YAML experiment configuration helpers."""

from __future__ import annotations

import argparse
import copy
import os
import shlex
from pathlib import Path
from typing import Any

import yaml

from data_pipeline.dataset_registry import load_dataset_config
from models.model_registry import get_model_group, resolve_model_name


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_TRAINING: dict[str, Any] = {
    "device": "cuda",
    "cuda_device": 0,
    "epochs": 120,
    "patience": 20,
    "height": 608,
    "width": 608,
    "lr": 1e-4,
    "encoder_lr": 1e-5,
    "weight_decay": 1e-4,
    "scheduler": "cosine",
    "warmup_epochs": 5,
    "freeze_encoder_epochs": 5,
    "loss": "combo",
    "label_smoothing": 0.03,
    "focal_weight": 0.25,
    "grad_clip": 1.0,
    "save_best_metric": "foreground_mIoU",
    "min_delta": 1e-3,
    "class_weights": None,
    "class_weight_clip_max": 20.0,
    "sampler_class_indices": None,
    "foreground_sampler": True,
    "foreground_sampler_max_weight": 5.0,
    "repeat_factor": 2,
    "augment": True,
    "strict_augment": False,
    "max_train_batches": None,
    "max_val_batches": None,
    "ema": True,
    "ema_decay": 0.999,
    "amp": True,
    "amp_dtype": "bfloat16",
    "channels_last": True,
    "torch_compile": False,
    "num_workers": 8,
    "threads": 8,
    "pretrained": True,
}


DEFAULT_SAFE_SWEEP: dict[str, Any] = {
    "batch_sizes": [16, 12, 8, 4, 2],
    "effective_batch_size": 32,
    "resume_last": True,
    "skip_done": True,
    "stop_on_failure": True,
}


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _deep_merge(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _as_int_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.replace(",", " ").split()
    return [int(v) for v in value]


def _normalize_model_entry(entry: Any, index: int) -> dict[str, Any]:
    if isinstance(entry, str):
        model = resolve_model_name(entry)
        return {
            "model": model,
            "model_id": model,
            "pretrained": None,
            "model_kwargs": {},
        }
    if not isinstance(entry, dict):
        raise TypeError(f"models[{index}] must be a string or mapping")
    model = resolve_model_name(str(entry.get("model", "")).strip())
    if not model:
        raise ValueError(f"models[{index}] is missing 'model'")
    model_id = str(entry.get("model_id") or model).strip()
    if not model_id:
        raise ValueError(f"models[{index}] has an empty model_id")
    model_kwargs = entry.get("model_kwargs") or {}
    if not isinstance(model_kwargs, dict):
        raise TypeError(f"models[{index}].model_kwargs must be a mapping")
    return {
        **entry,
        "model": model,
        "model_id": model_id,
        "pretrained": entry.get("pretrained"),
        "model_kwargs": model_kwargs,
    }


def _models_from_group(group_name: str) -> list[dict[str, Any]]:
    return [_normalize_model_entry(name, idx) for idx, name in enumerate(get_model_group(group_name))]


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    """Load and normalize an experiment YAML file."""
    config_path = _resolve_path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Missing experiment config: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Experiment config must be a YAML mapping: {config_path}")

    dataset = raw.get("dataset") or {}
    if not isinstance(dataset, dict):
        raise TypeError("experiment dataset section must be a mapping")
    dataset_config = load_dataset_config(
        dataset_config_name=dataset.get("dataset_config"),
        dataset_name=dataset.get("dataset_name") or "weedsgalore",
        class_mode=dataset.get("class_mode"),
    )
    dataset = {
        **dataset,
        "dataset_config": dataset_config["dataset_config_name"],
        "dataset_name": dataset_config["dataset_name"],
        "class_mode": dataset_config.get("class_mode"),
        "result_name": dataset.get("result_name") or dataset_config["result_name"],
        "resolved_config": dataset_config,
    }

    model_entries = raw.get("models")
    if model_entries is None:
        model_group = raw.get("model_group") or raw.get("training", {}).get("model_group") or "official_cpu"
        models = _models_from_group(str(model_group))
    else:
        if not isinstance(model_entries, list):
            raise TypeError("models must be a list")
        models = [_normalize_model_entry(entry, idx) for idx, entry in enumerate(model_entries)]
    if not models:
        raise ValueError(f"Experiment config has no models: {config_path}")

    config = {
        "experiment_name": raw.get("experiment_name") or config_path.stem,
        "config_path": str(config_path),
        "dataset": dataset,
        "models": models,
        "training": _deep_merge(DEFAULT_TRAINING, raw.get("training")),
        "safe_sweep": _deep_merge(DEFAULT_SAFE_SWEEP, raw.get("safe_sweep")),
        "raw": raw,
    }
    return config


def apply_env_overrides(config: dict[str, Any], environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Apply environment variable overrides in-place and return config."""
    environ = environ or os.environ
    dataset = config["dataset"]
    training = config["training"]
    safe = config["safe_sweep"]

    if environ.get("DATASET_CONFIG"):
        resolved = load_dataset_config(environ["DATASET_CONFIG"])
        dataset.update(
            {
                "dataset_config": resolved["dataset_config_name"],
                "dataset_name": resolved["dataset_name"],
                "class_mode": resolved.get("class_mode"),
                "resolved_config": resolved,
            }
        )
        dataset.setdefault("result_name", resolved["result_name"])
    if environ.get("RESULT_NAME"):
        dataset["result_name"] = environ["RESULT_NAME"]

    env_training = {
        "HEIGHT": ("height", int),
        "WIDTH": ("width", int),
        "EPOCHS": ("epochs", int),
        "PATIENCE": ("patience", int),
        "THREADS": ("threads", int),
        "NUM_WORKERS": ("num_workers", int),
        "CUDA_DEVICE": ("cuda_device", int),
        "LR": ("lr", float),
        "ENCODER_LR": ("encoder_lr", float),
        "WEIGHT_DECAY": ("weight_decay", float),
        "WARMUP_EPOCHS": ("warmup_epochs", int),
        "FREEZE_ENCODER_EPOCHS": ("freeze_encoder_epochs", int),
        "LOSS": ("loss", str),
        "LABEL_SMOOTHING": ("label_smoothing", float),
        "FOCAL_WEIGHT": ("focal_weight", float),
        "GRAD_CLIP": ("grad_clip", float),
        "SAVE_BEST_METRIC": ("save_best_metric", str),
        "MIN_DELTA": ("min_delta", float),
        "CLASS_WEIGHTS": ("class_weights", str),
        "CLASS_WEIGHT_CLIP_MAX": ("class_weight_clip_max", float),
        "SAMPLER_CLASS_INDICES": ("sampler_class_indices", str),
        "FOREGROUND_SAMPLER_MAX_WEIGHT": ("foreground_sampler_max_weight", float),
        "REPEAT_FACTOR": ("repeat_factor", int),
        "MAX_TRAIN_BATCHES": ("max_train_batches", int),
        "MAX_VAL_BATCHES": ("max_val_batches", int),
        "EMA_DECAY": ("ema_decay", float),
    }
    for env_key, (cfg_key, caster) in env_training.items():
        if environ.get(env_key) is not None:
            training[cfg_key] = caster(environ[env_key])

    if environ.get("PRETRAINED") is not None:
        value = _as_bool(environ["PRETRAINED"])
        training["pretrained"] = value
        for model in config["models"]:
            model["pretrained"] = value
    if environ.get("EMA") is not None:
        training["ema"] = _as_bool(environ["EMA"])
    if environ.get("AMP") is not None:
        training["amp"] = _as_bool(environ["AMP"])
    if environ.get("CHANNELS_LAST") is not None:
        training["channels_last"] = _as_bool(environ["CHANNELS_LAST"])
    if environ.get("FOREGROUND_SAMPLER") is not None:
        training["foreground_sampler"] = _as_bool(environ["FOREGROUND_SAMPLER"])
    if environ.get("AUGMENT") is not None:
        training["augment"] = _as_bool(environ["AUGMENT"])
    if environ.get("STRICT_AUGMENT") is not None:
        training["strict_augment"] = _as_bool(environ["STRICT_AUGMENT"])
    if environ.get("TORCH_COMPILE") is not None:
        training["torch_compile"] = _as_bool(environ["TORCH_COMPILE"])
    if environ.get("BATCH_SIZES"):
        safe["batch_sizes"] = _as_int_list(environ["BATCH_SIZES"])
    if environ.get("EFFECTIVE_BATCH_SIZE"):
        safe["effective_batch_size"] = int(environ["EFFECTIVE_BATCH_SIZE"])
    if environ.get("STOP_ON_FAILURE") is not None:
        safe["stop_on_failure"] = _as_bool(environ["STOP_ON_FAILURE"])
    if environ.get("RESUME_LAST") is not None:
        safe["resume_last"] = _as_bool(environ["RESUME_LAST"])
    if environ.get("SKIP_DONE") is not None:
        safe["skip_done"] = _as_bool(environ["SKIP_DONE"])
    return config


def select_models(config: dict[str, Any], models: str | None = None) -> list[dict[str, Any]]:
    selector = models or os.environ.get("MODELS")
    if not selector:
        return list(config["models"])
    requested = [item.strip() for item in selector.split(",") if item.strip()]
    selected = []
    missing = []
    for name in requested:
        match = next(
            (
                model
                for model in config["models"]
                if model["model_id"] == name or model["model"] == resolve_model_name(name)
            ),
            None,
        )
        if match is None:
            missing.append(name)
        else:
            selected.append(match)
    if missing:
        available = [m["model_id"] for m in config["models"]]
        raise ValueError(f"Unknown model selector(s) {missing}. Available model_id values: {available}")
    return selected


def shell_env_from_config(path: str | Path) -> dict[str, str]:
    """Return shell env defaults for legacy scripts without overriding existing env vars."""
    config = apply_env_overrides(load_experiment_config(path))
    dataset = config["dataset"]
    training = config["training"]
    safe = config["safe_sweep"]
    env = {
        "DATASET_CONFIG": dataset["dataset_config"],
        "RESULT_NAME": dataset["result_name"],
        "MODELS": ",".join(model["model"] for model in config["models"]),
        "HEIGHT": str(training["height"]),
        "WIDTH": str(training["width"]),
        "EPOCHS": str(training["epochs"]),
        "PATIENCE": str(training["patience"]),
        "THREADS": str(training["threads"]),
        "NUM_WORKERS": str(training["num_workers"]),
        "CUDA_DEVICE": str(training["cuda_device"]),
        "LR": str(training["lr"]),
        "ENCODER_LR": str(training["encoder_lr"]),
        "WEIGHT_DECAY": str(training["weight_decay"]),
        "WARMUP_EPOCHS": str(training["warmup_epochs"]),
        "FREEZE_ENCODER_EPOCHS": str(training["freeze_encoder_epochs"]),
        "LOSS": str(training["loss"]),
        "LABEL_SMOOTHING": str(training["label_smoothing"]),
        "FOCAL_WEIGHT": str(training["focal_weight"]),
        "GRAD_CLIP": str(training["grad_clip"]),
        "SAVE_BEST_METRIC": str(training["save_best_metric"]),
        "MIN_DELTA": str(training["min_delta"]),
        "CLASS_WEIGHT_CLIP_MAX": str(training["class_weight_clip_max"]),
        "FOREGROUND_SAMPLER": "1" if training["foreground_sampler"] else "0",
        "FOREGROUND_SAMPLER_MAX_WEIGHT": str(training["foreground_sampler_max_weight"]),
        "REPEAT_FACTOR": str(training["repeat_factor"]),
        "AUGMENT": "1" if training["augment"] else "0",
        "STRICT_AUGMENT": "1" if training["strict_augment"] else "0",
        "EMA": "1" if training["ema"] else "0",
        "EMA_DECAY": str(training["ema_decay"]),
        "AMP": "1" if training["amp"] else "0",
        "CHANNELS_LAST": "1" if training["channels_last"] else "0",
        "TORCH_COMPILE": "1" if training["torch_compile"] else "0",
        "BATCH_SIZES": " ".join(str(x) for x in safe["batch_sizes"]),
        "EFFECTIVE_BATCH_SIZE": str(safe["effective_batch_size"]),
        "STOP_ON_FAILURE": "1" if safe["stop_on_failure"] else "0",
        "RESUME_LAST": "1" if safe["resume_last"] else "0",
        "SKIP_DONE": "1" if safe["skip_done"] else "0",
    }
    if all(model.get("pretrained") is not None for model in config["models"]):
        values = {bool(model["pretrained"]) for model in config["models"]}
        if len(values) == 1:
            env["PRETRAINED"] = "1" if values.pop() else "0"
    if training.get("class_weights") is not None:
        class_weights = training["class_weights"]
        if isinstance(class_weights, (list, tuple)):
            class_weights = ",".join(str(x) for x in class_weights)
        env["CLASS_WEIGHTS"] = str(class_weights)
    if training.get("sampler_class_indices") is not None:
        sampler_indices = training["sampler_class_indices"]
        if isinstance(sampler_indices, (list, tuple)):
            sampler_indices = ",".join(str(x) for x in sampler_indices)
        env["SAMPLER_CLASS_INDICES"] = str(sampler_indices)
    if training.get("max_train_batches") is not None:
        env["MAX_TRAIN_BATCHES"] = str(training["max_train_batches"])
    if training.get("max_val_batches") is not None:
        env["MAX_VAL_BATCHES"] = str(training["max_val_batches"])
    return {key: value for key, value in env.items() if os.environ.get(key) is None}


def _main() -> None:
    parser = argparse.ArgumentParser(description="Experiment YAML helper.")
    parser.add_argument("--shell-env", help="Print shell assignments for a config.")
    args = parser.parse_args()
    if args.shell_env:
        for key, value in shell_env_from_config(args.shell_env).items():
            print(f"{key}={shlex.quote(str(value))}")


if __name__ == "__main__":
    _main()
