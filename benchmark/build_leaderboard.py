"""Build a compact leaderboard from accuracy and latency outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


MAIN_COLUMNS = [
    "model",
    "mIoU",
    "foreground_mIoU",
    "weed_iou",
    "crop_iou",
    "pixel_accuracy",
    "mean_dice",
    "images",
    "threads",
    "mean_ms",
    "median_ms",
    "p95_ms",
    "fps_mean",
    "fps_median",
    "dataset_config_name",
    "dataset_name",
    "class_mode",
    "result_name",
]

TRADEOFF_COLUMNS = [
    "model",
    "mIoU",
    "foreground_mIoU",
    "weed_iou",
    "crop_iou",
    "pixel_accuracy",
    "mean_dice",
    "threads",
    "mean_ms",
    "median_ms",
    "p95_ms",
    "fps_mean",
    "fps_median",
    "split",
    "images",
    "foreground_mean_dice",
    "mean_accuracy",
    "weed_macro_iou",
    "weed_macro_dice",
    "iou_0_background",
    "dice_0_background",
    "background_iou",
    "background_dice",
    "iou_1_crop",
    "dice_1_crop",
    "crop_dice",
    "iou_2_weed",
    "dice_2_weed",
    "weed_dice",
    "pred_dominant_class",
    "pred_dominant_fraction",
    "pred_frac_0_background",
    "pred_frac_1_crop",
    "pred_frac_2_weed",
    "target_dominant_class",
    "target_dominant_fraction",
    "target_frac_0_background",
    "target_frac_1_crop",
    "target_frac_2_weed",
    "class_schema",
    "dataset_config_name",
    "dataset_name",
    "class_mode",
    "result_name",
    "num_classes",
    "class_names",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a leaderboard for a result folder.")
    p.add_argument("--result-name", help="Result name under results/, for example phenobench_3class.")
    p.add_argument("--result-root", help="Explicit result folder. Overrides --result-name.")
    p.add_argument("--height", type=int, default=608)
    p.add_argument("--width", type=int, default=608)
    p.add_argument("--threads", type=int, help="Only use latency rows measured with this CPU thread count.")
    p.add_argument("--sort-by", default="foreground_mIoU")
    p.add_argument("--output", help="Output CSV path. Defaults to <result-root>/summary/leaderboard_<height>_cpu.csv.")
    p.add_argument("--write-markdown", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--write-tradeoff", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def resolve_result_root(result_root: str | None, result_name: str | None) -> Path:
    if result_root:
        root = Path(result_root)
        return root if root.is_absolute() else PROJECT_ROOT / root
    if result_name:
        return PROJECT_ROOT / "results" / result_name
    return PROJECT_ROOT / "results" / "weedsgalore_3class"


def _numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def load_accuracy(result_root: Path) -> pd.DataFrame:
    path = result_root / "accuracy" / "accuracy_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing accuracy summary: {path}")

    df = pd.read_csv(path)
    if "model" not in df.columns:
        raise RuntimeError(f"Accuracy CSV has no model column: {path}")

    df = _numeric(
        df,
        [
            "mIoU",
            "foreground_mIoU",
            "weed_iou",
            "crop_iou",
            "pixel_accuracy",
            "mean_dice",
            "images",
        ],
    )
    return df.drop_duplicates("model", keep="last")


def load_latency(result_root: Path, height: int, width: int, threads: int | None = None) -> pd.DataFrame:
    path = result_root / "latency" / "latency_summary.csv"
    if not path.exists():
        return pd.DataFrame(columns=["model"])

    df = pd.read_csv(path)
    if "model" not in df.columns:
        raise RuntimeError(f"Latency CSV has no model column: {path}")

    if "input_shape" in df.columns:
        expected_prefix = f"{height}x{width}x"
        df = df[df["input_shape"].astype(str).str.startswith(expected_prefix)]
    elif {"height", "width"}.issubset(df.columns):
        df = df[(df["height"].astype(int) == height) & (df["width"].astype(int) == width)]

    df = _numeric(
        df,
        [
            "threads",
            "mean_ms",
            "median_ms",
            "p95_ms",
            "fps_mean",
            "fps_median",
        ],
    )
    if threads is not None and "threads" in df.columns:
        df = df[df["threads"] == threads]
    if "mean_ms" in df.columns and not df.empty:
        return df.sort_values("mean_ms", ascending=True).drop_duplicates("model", keep="first")
    return df.drop_duplicates("model", keep="last")


def build_leaderboard(
    result_root: Path,
    height: int,
    width: int,
    sort_by: str = "foreground_mIoU",
    threads: int | None = None,
) -> pd.DataFrame:
    accuracy = load_accuracy(result_root)
    latency = load_latency(result_root, height, width, threads=threads)

    latency_cols = [
        c
        for c in ["model", "threads", "mean_ms", "median_ms", "p95_ms", "fps_mean", "fps_median"]
        if c in latency.columns
    ]
    if latency_cols and not latency.empty:
        leaderboard = accuracy.merge(latency[latency_cols], on="model", how="left")
    else:
        leaderboard = accuracy

    ordered = [c for c in MAIN_COLUMNS if c in leaderboard.columns]
    extra = [c for c in leaderboard.columns if c not in ordered]
    leaderboard = leaderboard[ordered + extra]

    if sort_by in leaderboard.columns:
        leaderboard = leaderboard.sort_values(sort_by, ascending=False)
    elif "mIoU" in leaderboard.columns:
        leaderboard = leaderboard.sort_values("mIoU", ascending=False)

    return leaderboard


def build_tradeoff_scores(df: pd.DataFrame) -> pd.DataFrame:
    tradeoff = df.copy()
    if "foreground_mIoU" not in tradeoff.columns or "mean_ms" not in tradeoff.columns:
        return pd.DataFrame()

    fg = pd.to_numeric(tradeoff["foreground_mIoU"], errors="coerce")
    ms = pd.to_numeric(tradeoff["mean_ms"], errors="coerce")
    valid = fg.notna() & ms.notna()
    if not valid.any():
        return pd.DataFrame()

    fg_range = fg[valid].max() - fg[valid].min()
    ms_range = ms[valid].max() - ms[valid].min()
    fg_norm = (fg - fg[valid].min()) / (fg_range + 1e-12)
    speed_norm = (ms[valid].max() - ms) / (ms_range + 1e-12)

    tradeoff["tradeoff_score"] = 0.65 * fg_norm + 0.35 * speed_norm
    tradeoff = tradeoff.sort_values("tradeoff_score", ascending=False, na_position="last")
    ordered = [c for c in TRADEOFF_COLUMNS if c in tradeoff.columns]
    extra = [c for c in tradeoff.columns if c not in ordered and c != "tradeoff_score"]
    return tradeoff[ordered + extra + ["tradeoff_score"]]


def write_leaderboard(df: pd.DataFrame, output: Path, write_markdown: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Saved CSV: {output}")

    if write_markdown:
        md_path = output.with_suffix(".md")
        try:
            md_path.write_text(df.to_markdown(index=False), encoding="utf-8")
        except ImportError:
            md_path.write_text(df.to_string(index=False), encoding="utf-8")
        print(f"Saved Markdown: {md_path}")


def write_tradeoff_scores(df: pd.DataFrame, leaderboard_output: Path) -> None:
    tradeoff = build_tradeoff_scores(df)
    if tradeoff.empty:
        print("Skipped tradeoff scores: missing foreground_mIoU or mean_ms.")
        return

    output = leaderboard_output.with_name(leaderboard_output.name.replace("leaderboard_", "tradeoff_scores_"))
    output.parent.mkdir(parents=True, exist_ok=True)
    tradeoff.to_csv(output, index=False)
    print(f"Saved tradeoff CSV: {output}")


def main() -> None:
    args = parse_args()
    result_root = resolve_result_root(args.result_root, args.result_name)
    default_name = f"leaderboard_{args.height}_cpu.csv"
    if args.threads is not None:
        default_name = f"leaderboard_{args.height}_cpu_{args.threads}threads.csv"
    output = Path(args.output) if args.output else result_root / "summary" / default_name
    if not output.is_absolute():
        output = PROJECT_ROOT / output

    leaderboard = build_leaderboard(result_root, args.height, args.width, args.sort_by, threads=args.threads)
    write_leaderboard(leaderboard, output, args.write_markdown)
    if args.write_tradeoff:
        write_tradeoff_scores(leaderboard, output)
    preview_cols = [c for c in MAIN_COLUMNS if c in leaderboard.columns]
    print(leaderboard[preview_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
