#!/usr/bin/env python3
"""Build reworked WeedsGalore baseline/proposed/combined leaderboards."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_CONFIG_DIR = PROJECT_ROOT / "configs" / "experiments" / "baselines"
PROPOSED_CONFIG_DIR = PROJECT_ROOT / "configs" / "experiments" / "proposed"
OUTPUT_DIR = PROJECT_ROOT / "results" / "weedsgalore_3class" / "summary"
RESOLUTIONS = (256, 608)

DISPLAY_NAMES = {
    "frontiers_attention_lite": "Frontiers Attention-Lite",
    "reslmffnet_agri": "ResLMFFNet-Agri",
    "hctnet_agri": "HCTNet-Agri",
    "milioto_bonnet_agri": "Milioto-Bonnet-Agri",
    "lightm_unet_agri": "LightM-UNet-Agri",
    "egcm_unet_agri": "EGCM-UNet-Agri",
    "fast_scnn_agri": "Fast-SCNN-Agri",
    "pidnet_s_agri": "PIDNet-S-Agri",
    "lmcsnet_agri": "LMCSNet-Agri",
    "pp_liteseg_agri": "PP-LiteSeg-Agri",
    "stdc_seg_agri": "STDC-Seg-Agri",
    "ddrnet_slim_agri": "DDRNet-Slim-Agri",
    "bisenetv2_agri": "BiSeNetV2-Agri",
    "proposed_tradeoff_fusion": "Proposed Tradeoff Fusion",
}

PROPOSED_VARIANTS = {
    "a_nomamba": "A-NoMamba",
    "b_h32mamba": "B-H32Mamba",
    "c_h16h32mamba": "C-H16H32Mamba",
    "d_h2refine": "D-H2Refine",
    "e_h2h1refine": "E-H2H1Refine",
    "f_h2lite_refine": "F-H2LiteRefine",
    "g_dualfast_h2refine": "G-DualFastH2Refine",
    "h_h1micro_refine": "H-H1MicroRefine",
    "i_h2refine_nomamba": "I-H2RefineNoMamba",
}

CSV_FIELDS = [
    "rank",
    "group",
    "display_name",
    "variant",
    "resolution",
    "model_key",
    "model_id",
    "mIoU",
    "foreground_mIoU",
    "crop_iou",
    "weed_iou",
    "pixel_accuracy",
    "mean_accuracy",
    "fps_mean",
    "mean_ms",
    "p95_ms",
    "threads",
    "trained_epochs",
    "best_val_score",
    "status",
    "config",
    "result_name",
    "result_dir",
    "checkpoint_best",
    "cpu_model",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=["all", "baselines", "proposed", "combined"], default="all")
    p.add_argument("--baseline-config-dir", default=str(BASELINE_CONFIG_DIR))
    p.add_argument("--proposed-config-dir", default=str(PROPOSED_CONFIG_DIR))
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.add_argument("--include-missing", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data["config_path"] = str(path)
    return data


def read_matching_csv(path: Path, model_id: str) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    for row in reversed(rows):
        if row.get("model") == model_id:
            return row
    return rows[-1]


def fnum(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def fmt(value: Any, digits: int = 4) -> str:
    number = fnum(value)
    if number is None:
        return "-"
    return f"{number:.{digits}f}"


def variant_name(group: str, model_id: str, model_kwargs: dict[str, Any], resolution: int) -> str:
    if group == "proposed":
        variant = str(model_kwargs.get("variant") or "")
        return PROPOSED_VARIANTS.get(variant, variant or model_id)
    return f"{resolution}x{resolution}"


def status_for(acc: dict[str, str], lat: dict[str, str], checkpoint: Path) -> str:
    parts: list[str] = []
    parts.append("acc" if acc else "no_acc")
    parts.append("lat" if lat else "no_lat")
    parts.append("ckpt" if checkpoint.exists() else "no_ckpt")
    return ",".join(parts)


def training_details(result_dir: Path, model_id: str) -> tuple[str, str]:
    row = read_matching_csv(result_dir / "training" / "training_summary.csv", model_id)
    if not row:
        return "", ""
    return row.get("epoch", ""), row.get("best_score", "")


def row_from_config(config_path: Path, group: str) -> list[dict[str, Any]]:
    config = load_yaml(config_path)
    result_name = str(config["dataset"]["result_name"]).strip().strip("/")
    result_dir = PROJECT_ROOT / "results" / result_name
    checkpoint_root = PROJECT_ROOT / "checkpoints" / result_name
    training = config.get("training", {})
    resolution = int(training.get("height") or training.get("width") or 0)
    rows: list[dict[str, Any]] = []

    for model in config.get("models", []):
        model_key = model["model"]
        model_id = model["model_id"]
        model_kwargs = model.get("model_kwargs") or {}
        accuracy = read_matching_csv(result_dir / "accuracy" / "accuracy_summary.csv", model_id)
        latency = read_matching_csv(result_dir / "latency" / "latency_summary.csv", model_id)
        checkpoint = checkpoint_root / model_id / "best.pth"
        trained_epochs, best_val_score = training_details(result_dir, model_id)
        rows.append(
            {
                "group": group,
                "display_name": DISPLAY_NAMES.get(model_key, model_key),
                "variant": variant_name(group, model_id, model_kwargs, resolution),
                "resolution": resolution,
                "model_key": model_key,
                "model_id": model_id,
                "mIoU": accuracy.get("mIoU", ""),
                "foreground_mIoU": accuracy.get("foreground_mIoU", ""),
                "crop_iou": accuracy.get("crop_iou", ""),
                "weed_iou": accuracy.get("weed_iou", ""),
                "pixel_accuracy": accuracy.get("pixel_accuracy", ""),
                "mean_accuracy": accuracy.get("mean_accuracy", ""),
                "fps_mean": latency.get("fps_mean", ""),
                "mean_ms": latency.get("mean_ms", ""),
                "p95_ms": latency.get("p95_ms", ""),
                "threads": latency.get("threads", ""),
                "trained_epochs": trained_epochs,
                "best_val_score": best_val_score,
                "status": status_for(accuracy, latency, checkpoint),
                "config": str(config_path.relative_to(PROJECT_ROOT)),
                "result_name": result_name,
                "result_dir": str(result_dir.relative_to(PROJECT_ROOT)),
                "checkpoint_best": str(checkpoint.relative_to(PROJECT_ROOT)),
                "cpu_model": latency.get("cpu_model", ""),
            }
        )
    return rows


def load_group(config_dir: Path, group: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config_path in sorted(config_dir.glob("*.yaml")):
        rows.extend(row_from_config(config_path, group))
    return rows


def sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            fnum(row.get("mIoU")) is not None,
            fnum(row.get("mIoU")) or -1.0,
            fnum(row.get("foreground_mIoU")) or -1.0,
            fnum(row.get("fps_mean")) or -1.0,
        ),
        reverse=True,
    )


def ranked(rows: list[dict[str, Any]], include_missing: bool) -> list[dict[str, Any]]:
    filtered = rows if include_missing else [r for r in rows if fnum(r.get("mIoU")) is not None]
    out = []
    for idx, row in enumerate(sort_rows(filtered), 1):
        item = dict(row)
        item["rank"] = idx
        out.append(item)
    return out


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def write_json(rows: list[dict[str, Any]], path: Path) -> None:
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def best_row(rows: list[dict[str, Any]], key: str, higher: bool = True) -> dict[str, Any] | None:
    valid = [row for row in rows if fnum(row.get(key)) is not None]
    if not valid:
        return None
    return sorted(valid, key=lambda row: fnum(row.get(key)) or 0.0, reverse=higher)[0]


def resolution_rows(rows: list[dict[str, Any]], resolution: int) -> list[dict[str, Any]]:
    return [row for row in rows if int(row.get("resolution") or 0) == resolution]


def resolution_ranked(rows: list[dict[str, Any]], resolution: int, include_missing: bool) -> list[dict[str, Any]]:
    return ranked(resolution_rows(rows, resolution), include_missing)


def write_leaderboard_table(lines: list[str], rows: list[dict[str, Any]], resolution: int) -> None:
    lines += [
        f"## {resolution}x{resolution} Leaderboard",
        "",
    ]
    if not rows:
        lines += [
            f"No {resolution}x{resolution} rows found yet.",
            "",
        ]
        return
    lines += [
        "| Rank | Group | Model | Variant | mIoU | FG mIoU | Crop IoU | Weed IoU | CPU FPS | CPU ms | Status |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['rank']} | {row['group']} | {row['display_name']} | {row['variant']} | "
            f"{fmt(row['mIoU'])} | {fmt(row['foreground_mIoU'])} | "
            f"{fmt(row['crop_iou'])} | {fmt(row['weed_iou'])} | {fmt(row['fps_mean'], 2)} | "
            f"{fmt(row['mean_ms'], 2)} | {row['status']} |"
        )
    lines.append("")


def write_detail_table(lines: list[str], rows: list[dict[str, Any]], resolution: int) -> None:
    lines += [
        f"### {resolution}x{resolution} Details",
        "",
    ]
    if not rows:
        lines += [
            f"No {resolution}x{resolution} details yet.",
            "",
        ]
        return
    lines += [
        "| Rank | Model ID | Config | Result Folder | Best Checkpoint | Epochs | Best Val Score | CPU |",
        "|---:|---|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['rank']} | `{row['model_id']}` | `{row['config']}` | `{row['result_dir']}` | "
            f"`{row['checkpoint_best']}` | {row.get('trained_epochs') or '-'} | "
            f"{fmt(row.get('best_val_score'))} | {row.get('cpu_model') or '-'} |"
        )
    lines.append("")


def write_markdown(rows: list[dict[str, Any]], path: Path, title: str, include_missing: bool) -> None:
    valid = [row for row in rows if fnum(row.get("mIoU")) is not None]
    best_acc = best_row(valid, "mIoU")
    fastest = best_row(valid, "fps_mean")
    best_256 = best_row([row for row in valid if int(row.get("resolution") or 0) == 256], "mIoU")
    best_608 = best_row([row for row in valid if int(row.get("resolution") or 0) == 608], "mIoU")

    lines = [
        f"# {title}",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Summary",
        "",
        f"- Rows: {len(rows)}",
        f"- Complete metric rows: {len(valid)}",
        f"- 256x256 rows: {len(resolution_rows(rows, 256))}",
        f"- 608x608 rows: {len(resolution_rows(rows, 608))}",
    ]
    for label, row in [
        ("Best mIoU", best_acc),
        ("Fastest CPU FPS", fastest),
        ("Best 256x256 mIoU", best_256),
        ("Best 608x608 mIoU", best_608),
    ]:
        if row:
            lines.append(
                f"- {label}: {row['display_name']} {row['variant']} "
                f"({fmt(row['mIoU'])} mIoU, {fmt(row['fps_mean'], 2)} FPS)"
            )

    lines.append("")
    for resolution in RESOLUTIONS:
        current = resolution_ranked(rows, resolution, include_missing)
        write_leaderboard_table(lines, current, resolution)
        write_detail_table(lines, current, resolution)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_bundle(name: str, title: str, rows: list[dict[str, Any]], output_dir: Path, include_missing: bool) -> None:
    ranked_rows = ranked(rows, include_missing)
    write_csv(ranked_rows, output_dir / f"{name}.csv")
    write_json(ranked_rows, output_dir / f"{name}.json")
    for resolution in RESOLUTIONS:
        current = resolution_ranked(rows, resolution, include_missing)
        write_csv(current, output_dir / f"{name}_{resolution}.csv")
        write_json(current, output_dir / f"{name}_{resolution}.json")
    write_markdown(ranked_rows, output_dir / f"{name}.md", title, include_missing)
    print(f"Wrote {output_dir / f'{name}.csv'}")
    for resolution in RESOLUTIONS:
        print(f"Wrote {output_dir / f'{name}_{resolution}.csv'}")
    print(f"Wrote {output_dir / f'{name}.md'}")


def main() -> None:
    args = parse_args()
    baseline_dir = Path(args.baseline_config_dir)
    proposed_dir = Path(args.proposed_config_dir)
    output_dir = Path(args.output_dir)
    if not baseline_dir.is_absolute():
        baseline_dir = PROJECT_ROOT / baseline_dir
    if not proposed_dir.is_absolute():
        proposed_dir = PROJECT_ROOT / proposed_dir
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    baseline_rows = load_group(baseline_dir, "baseline")
    proposed_rows = load_group(proposed_dir, "proposed")
    combined_rows = baseline_rows + proposed_rows

    if args.scope in {"all", "baselines"}:
        write_bundle(
            "reworked_baselines_leaderboard",
            "Reworked WeedsGalore Baseline Leaderboard",
            baseline_rows,
            output_dir,
            args.include_missing,
        )
    if args.scope in {"all", "proposed"}:
        write_bundle(
            "reworked_proposed_leaderboard",
            "Reworked WeedsGalore Proposed Model Leaderboard",
            proposed_rows,
            output_dir,
            args.include_missing,
        )
    if args.scope in {"all", "combined"}:
        write_bundle(
            "reworked_combined_leaderboard",
            "Reworked WeedsGalore Combined Leaderboard",
            combined_rows,
            output_dir,
            args.include_missing,
        )


if __name__ == "__main__":
    main()
