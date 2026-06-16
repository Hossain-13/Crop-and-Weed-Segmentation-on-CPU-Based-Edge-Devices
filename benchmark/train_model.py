"""Train one official/trusted segmentation model."""

from __future__ import annotations

import argparse
import sys
import math
import json
from pathlib import Path
import gc
import torch
import pandas as pd
import yaml
from torch.utils.data import ConcatDataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.agri_dataset import AgriSegmentationDataset
from data_pipeline.augmentations import build_transforms, describe_augmentation_pipeline
from data_pipeline.constants import (
    CLASS_SCHEMA,
    CLASS_NAMES,
    IGNORE_INDEX,
    INPUT_CHANNELS,
    NUM_CLASSES,
    parse_class_names,
    parse_indices,
)
from data_pipeline.dataset_registry import load_dataset_config
from data_pipeline.sampling import build_weighted_sampler, compute_foreground_sample_weights
from data_pipeline.stats import compute_class_weights, default_class_weights, load_dataset_stats
from models.model_registry import get_model, resolve_model_name
from utils.csv_utils import append_row_csv, write_rows_csv
from utils.device_utils import describe_device, get_device
from utils.logging_utils import append_history, log_script_error, log_script_start
from utils.losses import build_loss
from utils.manifest_utils import write_manifest
from utils.model_utils import set_encoder_trainable, split_encoder_head_parameters
from utils.seed import set_seed
from utils.training_engine import (
    EMAHelper,
    build_scheduler,
    load_training_checkpoint,
    save_checkpoint,
    train_one_epoch,
    validate_one_epoch,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train one segmentation model with the modular CPU/CUDA/DML pipeline.")
    p.add_argument("--model", required=True)
    p.add_argument("--model-id", help="Output/checkpoint identifier. Defaults to --model.")
    p.add_argument("--model-kwargs", help="YAML/JSON mapping of model-specific keyword arguments.")
    p.add_argument("--data-root", default="data")
    p.add_argument("--dataset-name")
    p.add_argument("--dataset-config")
    p.add_argument("--class-mode")
    p.add_argument("--result-name")
    p.add_argument("--train-split", default="train")
    p.add_argument("--val-split", default="val")
    p.add_argument("--input-channels", type=int)
    p.add_argument("--num-classes", type=int)
    p.add_argument("--class-names")
    p.add_argument("--normalization-mode")
    p.add_argument("--strict-label-check", action="store_true")
    p.add_argument("--height", type=int, default=608)
    p.add_argument("--width", type=int, default=608)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--effective-batch-size", type=int, default=8)
    p.add_argument("--repeat-factor", type=int, default=2)
    p.add_argument("--foreground-sampler", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--foreground-sampler-max-weight", type=float, default=5.0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--encoder-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "poly", "none"])
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--loss", default="ce_dice", choices=["ce_dice", "combo", "paper_dice_ce", "ce", "dice", "focal"])
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--focal-weight", type=float, default=0.2)
    p.add_argument("--grad-clip", type=float, default=0.0)
    p.add_argument("--use-class-weight-scale", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--class-weights",
        help="Comma-separated explicit class weights. Overrides dataset-derived median-frequency weights.",
    )
    p.add_argument(
        "--class-weight-clip-max",
        type=float,
        default=20.0,
        help="Maximum dataset-derived class weight when --class-weights is not set.",
    )
    p.add_argument(
        "--sampler-class-indices",
        help="Comma-separated class ids used by --foreground-sampler. Defaults to crop+weed foreground.",
    )
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--strict-augment", action="store_true", help="Fail if augmentations unavailable (requires albumentations).")
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--init-weights",
        help=(
            "Optional checkpoint used only to initialize model weights for a new run. "
            "Optimizer/scheduler state and checkpoint epoch are ignored."
        ),
    )
    p.add_argument("--resume")
    p.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "dml"])
    p.add_argument("--cuda-device", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-best-metric", default="foreground_mIoU")
    p.add_argument("--freeze-encoder-epochs", type=int, default=3)
    p.add_argument("--freeze-encoder-forever", action="store_true")
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--min-delta", type=float, default=1e-3)
    p.add_argument("--ema", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--output-dir")
    p.add_argument("--checkpoint-dir")
    p.add_argument("--stats-sample-limit", type=int)
    p.add_argument("--force-recompute-stats", action="store_true")
    p.add_argument("--max-train-batches", type=int)
    p.add_argument("--max-val-batches", type=int)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="Use CUDA automatic mixed precision.")
    p.add_argument("--amp-dtype", default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--matmul-precision", default="high", choices=["highest", "high", "medium"])
    p.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--torch-compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--dml-safe-mode", action="store_true", help="Enable DirectML safety mode: batch_size=1, grad_clip=0, amp=false, freeze_encoder_forever=true.")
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


def resolve_data_root(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def main():
    args = parse_args()
    log_script_start("train_model.py", args)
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
        args.output_dir = args.output_dir or f"results/{args.result_name}/training"
        args.checkpoint_dir = args.checkpoint_dir or f"checkpoints/{args.result_name}"
        ckpt_dir = PROJECT_ROOT / args.checkpoint_dir / args.model_id
        class_names = parse_class_names(args.class_names, args.num_classes)
        ignore_index = int(dataset_config.get("ignore_index", IGNORE_INDEX))
        weed_class_indices = tuple(int(x) for x in dataset_config.get("weed_class_indices", []))
        append_history(
            f"Using dataset config {args.dataset_config}: dataset={args.dataset_name}, "
            f"class_mode={args.class_mode}, result_name={args.result_name}, classes={class_names}"
        )
        if args.device == "cuda":
            torch.cuda.set_device(args.cuda_device)
        device = get_device(args.device)
        append_history(f"train_model.py selected device: {args.device} ({describe_device(args.device)})")
        
        # DirectML safe mode activation
        if args.dml_safe_mode:
            if args.device != "dml":
                append_history("WARNING: --dml-safe-mode specified but device is not 'dml'; ignoring.")
            else:
                append_history("DirectML SAFE MODE enabled: batch_size=1, grad_clip=0, amp=False, freeze_encoder_forever=True")
                args.batch_size = 1
                args.grad_clip = 0.0
                args.amp = False
                args.freeze_encoder_forever = True
        
        # DirectML safety checks (even if not --dml-safe-mode)
        if args.device == "dml":
            if args.batch_size > 1:
                append_history(f"DirectML safety: overriding batch_size {args.batch_size} -> 1")
                args.batch_size = 1

            if args.grad_clip > 0:
                append_history(f"DirectML safety: overriding grad_clip {args.grad_clip} -> 0")
                args.grad_clip = 0.0

            if args.height >= 608 and not args.freeze_encoder_forever:
                append_history("[WARNING] DirectML with 608x608 and encoder unfreezing may OOM. Consider using --dml-safe-mode.")
        
        # Check if augmentation is available if requested
        if args.augment or args.strict_augment:
            try:
                import albumentations
                append_history("Albumentations is available for strong augmentation.")
            except ImportError:
                if args.strict_augment:
                    raise RuntimeError("--strict-augment requires albumentations to be installed. Please: pip install albumentations")
                append_history("WARNING: Albumentations not available; using fallback augmentation (weaker).")

        if args.device == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision(args.matmul_precision)
        if args.amp is None:
            args.amp = args.device == "cuda"
        if args.device != "cuda" and args.amp:
            append_history(f"AMP requested on {args.device}; disabling because AMP is CUDA-only in this pipeline.")
            args.amp = False
        if args.device == "cuda" and args.amp and args.amp_dtype == "bfloat16":
            if hasattr(torch.cuda, "is_bf16_supported") and not torch.cuda.is_bf16_supported():
                append_history("bfloat16 AMP not supported on this CUDA device; falling back to float16.")
                print("WARNING: bfloat16 AMP not supported on this CUDA device; falling back to float16.")
                args.amp_dtype = "float16"
        use_scaler = bool(args.device == "cuda" and args.amp and args.amp_dtype == "float16")
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        append_history(f"AMP enabled: {args.amp}; amp_dtype={args.amp_dtype}; grad_scaler={use_scaler}")
        set_seed(args.seed)
        torch.set_num_threads(args.threads)
        try:
            torch.set_num_interop_threads(args.threads)
        except RuntimeError:
            pass

        data_root = resolve_data_root(args.data_root)
        stats = load_dataset_stats(
            data_root,
            dataset_name=args.dataset_name,
            split=args.train_split,
            num_classes=args.num_classes,
            input_channels=args.input_channels,
            sample_limit=args.stats_sample_limit,
            force_recompute=args.force_recompute_stats,
            dataset_config_name=args.dataset_config,
            dataset_config=dataset_config,
        )
        mean = stats["mean"][: args.input_channels]
        std = stats["std"][: args.input_channels]
        if args.class_weights:
            class_weights = [float(x.strip()) for x in args.class_weights.split(",") if x.strip()]
            if len(class_weights) != args.num_classes:
                raise ValueError(
                    f"--class-weights expected {args.num_classes} values for {args.dataset_config}, "
                    f"got {len(class_weights)}: {class_weights}"
                )
        else:
            scale = None
            if args.use_class_weight_scale:
                from data_pipeline.constants import CLASS_WEIGHT_SCALE

                scale = CLASS_WEIGHT_SCALE
            class_weights = compute_class_weights(
                stats["class_hist"],
                class_weight_scale=scale,
                clip_max=args.class_weight_clip_max,
            )[: args.num_classes]
        append_history(f"Class weights for {args.model}: {class_weights}")

        # Log augmentation pipeline
        aug_pipeline = describe_augmentation_pipeline()
        append_history(f"Augmentation pipeline: {aug_pipeline}")
        if "weak" in aug_pipeline and args.augment:
            print("[WARNING] Using fallback augmentation (albumentations not available). Consider: pip install albumentations")

        train_tf = build_transforms(args.height, args.width, mean=mean, std=std, train=True, augment=args.augment)
        val_tf = build_transforms(args.height, args.width, mean=mean, std=std, train=False)
        base_train_ds = AgriSegmentationDataset(
            data_root,
            args.train_split,
            args.height,
            args.width,
            args.input_channels,
            args.dataset_name,
            transform=train_tf,
            num_classes=args.num_classes,
            ignore_index=int(dataset_config.get("ignore_index", IGNORE_INDEX)),
            mask_remap=None,
            dataset_config_name=args.dataset_config,
            dataset_config=dataset_config,
            normalization_mode=args.normalization_mode,
            strict_label_check=args.strict_label_check,
        )
        sampler = None
        if args.foreground_sampler:
            sampler_class_indices = parse_indices(args.sampler_class_indices, default=(1, 2))
            sample_weights = compute_foreground_sample_weights(
                base_train_ds,
                foreground_class_indices=sampler_class_indices,
                min_weight=1.0,
                max_weight=args.foreground_sampler_max_weight,
            )
            sampler = build_weighted_sampler(sample_weights, repeat_factor=args.repeat_factor)
            append_history(
                f"Foreground sampler for {args.model}: classes={sampler_class_indices}, "
                f"min={min(sample_weights):.3f}, "
                f"max={max(sample_weights):.3f}, mean={sum(sample_weights) / len(sample_weights):.3f}"
            )
        train_ds = base_train_ds
        if args.repeat_factor > 1:
            train_ds = ConcatDataset([train_ds] * args.repeat_factor)
        val_ds = AgriSegmentationDataset(
            data_root,
            args.val_split,
            args.height,
            args.width,
            args.input_channels,
            args.dataset_name,
            transform=val_tf,
            num_classes=args.num_classes,
            ignore_index=int(dataset_config.get("ignore_index", IGNORE_INDEX)),
            mask_remap=None,
            dataset_config_name=args.dataset_config,
            dataset_config=dataset_config,
            normalization_mode=args.normalization_mode,
            strict_label_check=args.strict_label_check,
        )
        pin_memory = (args.device == "cuda") if args.pin_memory is None else args.pin_memory
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=args.num_workers > 0,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=args.num_workers > 0,
        )

        model = get_model(
            args.model,
            args.num_classes,
            args.input_channels,
            pretrained=args.pretrained,
            model_kwargs=args.model_kwargs,
        ).to(device)
        if args.channels_last and args.device == "cuda":
            model = model.to(memory_format=torch.channels_last)
        frozen_params = 0
        if args.freeze_encoder_epochs > 0:
            frozen_params = set_encoder_trainable(model, False)
            if frozen_params:
                append_history(f"Frozen encoder for first {args.freeze_encoder_epochs} epochs: {frozen_params} params")
        encoder_params, head_params = split_encoder_head_parameters(model)
        param_groups = []
        if encoder_params:
            param_groups.append({"params": encoder_params, "lr": args.encoder_lr, "name": "encoder"})
        if head_params:
            param_groups.append({"params": head_params, "lr": args.lr, "name": "head"})
        optimizer = torch.optim.AdamW(param_groups or model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)
        criterion = build_loss(
            args.loss,
            class_weights,
            ignore_index=ignore_index,
            label_smoothing=args.label_smoothing,
            focal_weight=args.focal_weight,
        ).to(device)
        scheduler = build_scheduler(optimizer, args.scheduler, args.epochs, args.warmup_epochs)
        accumulation_steps = max(1, math.ceil(args.effective_batch_size / max(args.batch_size, 1)))
        if args.torch_compile:
            if args.device != "cuda":
                append_history(f"torch.compile requested on {args.device}; skipping because CUDA is the supported compile target.")
            else:
                model = torch.compile(model)
                append_history(f"Compiled {args.model} with torch.compile for CUDA.")

        start_epoch = 1
        best_score = -1.0
        if args.auto_resume and not args.resume:
            last_checkpoint = ckpt_dir / "last.pth"
            if last_checkpoint.exists():
                args.resume = str(last_checkpoint)
                append_history(f"Auto-resume enabled for {args.model}; using {last_checkpoint}")
        if args.init_weights and args.resume:
            append_history(
                f"Both --init-weights and --resume were provided for {args.model}; "
                f"using resume checkpoint {args.resume} and ignoring init weights."
            )
        elif args.init_weights:
            init_next_epoch, init_best_score = load_training_checkpoint(
                args.init_weights,
                model,
                optimizer=None,
                device=device,
                scheduler=None,
                filter_mismatched=True,
            )
            checkpoint_epoch = max(0, init_next_epoch - 1)
            append_history(
                f"Initialized {args.model} weights from {args.init_weights}; "
                f"checkpoint_epoch={checkpoint_epoch}; checkpoint_best_score={init_best_score}; "
                "optimizer/scheduler state ignored."
            )
            print(
                f"Initialized weights from {args.init_weights}; "
                "starting a fresh fine-tune at epoch 1."
            )
        if args.resume:
            start_epoch, best_score = load_training_checkpoint(args.resume, model, optimizer, device, scheduler=scheduler)
            append_history(f"Resumed {args.model} from {args.resume}; next_epoch={start_epoch}; best_score={best_score}")
            print(f"Resumed from {args.resume}; next epoch={start_epoch}; best_score={best_score:.4f}")
        if frozen_params and not args.freeze_encoder_forever and start_epoch > args.freeze_encoder_epochs:
            set_encoder_trainable(model, True)
        ema = EMAHelper(model, decay=args.ema_decay) if args.ema else None

        output_dir = PROJECT_ROOT / args.output_dir
        model_output_dir = output_dir / args.model_id if args.result_name != "official_3class" else output_dir
        model_output_dir.mkdir(parents=True, exist_ok=True)
        write_manifest(
            model_output_dir / "manifest.json",
            {
                "script": "train_model.py",
                "dataset_config_name": args.dataset_config,
                "dataset_name": args.dataset_name,
                "class_mode": args.class_mode,
                "result_name": args.result_name,
                "dataset_config": dataset_config,
                "model": args.model,
                "model_id": args.model_id,
                "model_kwargs": args.model_kwargs,
                "init_weights": args.init_weights,
                "resume": args.resume,
                "checkpoint_dir": str(ckpt_dir),
                "output_dir": str(model_output_dir),
                "num_classes": args.num_classes,
                "class_names": class_names,
                "weed_class_indices": weed_class_indices,
                "input_channels": args.input_channels,
                "band_order": dataset_config.get("band_order", []),
                "height": args.height,
                "width": args.width,
                "device": args.device,
                "amp": args.amp,
                "amp_dtype": args.amp_dtype if args.amp else None,
                "channels_last": args.channels_last,
                "torch_compile": args.torch_compile,
            },
        )
        rows = []
        print(
            f"Training {args.model_id} ({args.model}) | device={args.device} pretrained={args.pretrained} "
            f"train={len(train_ds)} val={len(val_ds)} input={args.input_channels}x{args.height}x{args.width}"
        )

        epochs_no_improve = 0
        final_epoch = start_epoch - 1
        early_stopped = False
        for epoch in range(start_epoch, args.epochs + 1):
            final_epoch = epoch
            if (
                frozen_params
                and not args.freeze_encoder_forever
                and epoch == args.freeze_encoder_epochs + 1
            ):
                unfrozen = set_encoder_trainable(model, True)
                append_history(f"Unfroze encoder at epoch {epoch}: {unfrozen} params")
                print(f"Unfroze encoder at epoch {epoch}.")

            train_loss = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                epoch,
                accumulation_steps=accumulation_steps,
                grad_clip=args.grad_clip,
                max_batches=args.max_train_batches,
                use_amp=args.amp,
                amp_dtype=args.amp_dtype,
                channels_last=args.channels_last and args.device == "cuda",
                scaler=scaler,
                ema=ema,
            )

            if ema is not None:
                ema.store(model)
                ema.copy_to(model)
            val_metrics = validate_one_epoch(
                model,
                val_loader,
                criterion,
                device,
                args.num_classes,
                class_names,
                epoch,
                ignore_index=ignore_index,
                weed_class_indices=weed_class_indices,
                max_batches=args.max_val_batches,
                use_amp=args.amp,
                amp_dtype=args.amp_dtype,
                channels_last=args.channels_last and args.device == "cuda",
            )
            confusion_matrix_epoch = val_metrics.pop("_confusion_matrix", None)
            
            # Check for prediction collapse warning
            if "_collapse_warning" in val_metrics:
                warning_msg = val_metrics.pop("_collapse_warning")
                append_history(warning_msg)
                print(f"[WARNING] {warning_msg}")
            if confusion_matrix_epoch is not None and args.result_name != "official_3class":
                cm_dir = model_output_dir / "confusion_matrices"
                cm_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(confusion_matrix_epoch, index=class_names, columns=class_names).to_csv(
                    cm_dir / f"confusion_epoch_{epoch:03d}.csv"
                )
            
            current_score = float(val_metrics.get(args.save_best_metric, val_metrics["mIoU"]))
            improved = current_score > best_score + args.min_delta
            if improved:
                best_score = current_score
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if scheduler is not None:
                scheduler.step()
            
            last_path = ckpt_dir / "last.pth"
            save_checkpoint(last_path, model, optimizer, epoch, best_score, args, scheduler=scheduler)
            if improved:
                save_checkpoint(ckpt_dir / "best.pth", model, optimizer, epoch, best_score, args, scheduler=scheduler)
                print(f"Saved new best checkpoint: {ckpt_dir / 'best.pth'}")

            if ema is not None:
                ema.restore(model)

            row = {
                "model": args.model_id,
                "base_model": args.model,
                "model_kwargs": json.dumps(args.model_kwargs, sort_keys=True),
                "init_weights": args.init_weights or "",
                "resume": args.resume or "",
                "dataset_config_name": args.dataset_config,
                "dataset_name": args.dataset_name,
                "class_mode": args.class_mode,
                "result_name": args.result_name,
                "device": args.device,
                "class_schema": args.dataset_config,
                "num_classes": args.num_classes,
                "class_names": ",".join(class_names),
                "pretrained": args.pretrained,
                "amp": args.amp,
                "amp_dtype": args.amp_dtype if args.amp else "",
                "channels_last": args.channels_last,
                "torch_compile": args.torch_compile,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["val_loss"],
                "best_score": best_score,
                "best_metric": args.save_best_metric,
                "lr": optimizer.param_groups[-1]["lr"],
                "encoder_lr": optimizer.param_groups[0]["lr"] if encoder_params else "",
                "loss": args.loss,
                "effective_batch_size": args.batch_size * accumulation_steps,
                **{k: v for k, v in val_metrics.items() if k != "val_loss"},
            }
            rows.append(row)
            append_row_csv(output_dir / "training_summary.csv", row)
            if args.result_name != "official_3class":
                append_row_csv(model_output_dir / "epoch_metrics.csv", row)
            print(
                f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_metrics['val_loss']:.4f}, "
                f"mIoU={val_metrics['mIoU']:.4f}, foreground_mIoU={val_metrics['foreground_mIoU']:.4f}, "
                f"pred_dom={val_metrics.get('pred_dominant_class')}:{val_metrics.get('pred_dominant_fraction'):.3f}"
            )

            if args.early_stopping and epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}; no mIoU improvement for {args.patience} epochs.")
                early_stopped = True
                break
            

        per_run_csv = (
            output_dir / f"{args.model_id}_train_log.csv"
            if args.result_name == "official_3class"
            else model_output_dir / "training_log.csv"
        )
        write_rows_csv(per_run_csv, rows)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        completion = {
            "completed": True,
            "model": args.model_id,
            "base_model": args.model,
            "model_kwargs": args.model_kwargs,
            "init_weights": args.init_weights,
            "resume": args.resume,
            "dataset_config_name": args.dataset_config,
            "dataset_name": args.dataset_name,
            "class_mode": args.class_mode,
            "result_name": args.result_name,
            "final_epoch": final_epoch,
            "target_epochs": args.epochs,
            "next_epoch": final_epoch + 1,
            "early_stopped": early_stopped,
            "best_score": best_score,
            "best_metric": args.save_best_metric,
            "checkpoint_last": str(ckpt_dir / "last.pth"),
            "checkpoint_best": str(ckpt_dir / "best.pth"),
            "training_log": str(per_run_csv),
        }
        completion_paths = [ckpt_dir / "training_complete.json"]
        if args.result_name == "official_3class":
            completion_paths.append(output_dir / f"{args.model_id}_training_complete.json")
        else:
            completion_paths.append(model_output_dir / "training_complete.json")
        for completion_path in completion_paths:
            completion_path.parent.mkdir(parents=True, exist_ok=True)
            with completion_path.open("w", encoding="utf-8") as f:
                json.dump(completion, f, indent=2)
        append_history(f"train_model.py completed {args.model_id}; wrote {per_run_csv}; checkpoints={ckpt_dir}")
        print(f"Training log saved to {per_run_csv}")
        print(f"Checkpoints saved in {ckpt_dir}")
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    except Exception as exc:
        log_script_error("train_model.py", exc)
        raise


if __name__ == "__main__":
    main()
