"""Build one leaderboard from multiple result folders."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.build_leaderboard import build_leaderboard, resolve_result_root


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--entry",
        action="append",
        required=True,
        help="Leaderboard source as label=result_name or label:path/to/result_root.",
    )
    p.add_argument("--height", type=int, default=608)
    p.add_argument("--width", type=int, default=608)
    p.add_argument("--threads", type=int)
    p.add_argument("--sort-by", default="foreground_mIoU")
    p.add_argument("--output", required=True)
    p.add_argument("--write-markdown", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def parse_entry(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise ValueError(f"--entry must be label=result_name, got: {value}")
    label, source = value.split("=", 1)
    label = label.strip()
    source = source.strip()
    if not label or not source:
        raise ValueError(f"--entry must be label=result_name, got: {value}")
    return label, source


def load_entry(label: str, source: str, args: argparse.Namespace) -> pd.DataFrame:
    explicit_path = Path(source)
    if explicit_path.exists() or source.startswith(("results/", "/", ".")):
        root = resolve_result_root(source, None)
        result_name = str(root.relative_to(PROJECT_ROOT / "results")) if root.is_relative_to(PROJECT_ROOT / "results") else str(root)
    else:
        root = resolve_result_root(None, source)
        result_name = source

    df = build_leaderboard(root, args.height, args.width, sort_by=args.sort_by, threads=args.threads)
    df = df.copy()
    df.insert(0, "source_label", label)
    df.insert(1, "source_result", result_name)
    df.insert(2, "source_rank", range(1, len(df) + 1))
    return df


def main() -> None:
    args = parse_args()
    frames = []
    for raw_entry in args.entry:
        label, source = parse_entry(raw_entry)
        try:
            frame = load_entry(label, source, args)
        except FileNotFoundError as exc:
            print(f"[WARN] Skipping {label}: {exc}")
            continue
        if frame.empty:
            print(f"[WARN] Skipping {label}: empty leaderboard")
            continue
        frames.append(frame)

    if not frames:
        raise SystemExit("No leaderboard rows were available.")

    combined = pd.concat(frames, ignore_index=True, sort=False)
    if args.sort_by in combined.columns:
        combined[args.sort_by] = pd.to_numeric(combined[args.sort_by], errors="coerce")
        combined = combined.sort_values(args.sort_by, ascending=False, na_position="last")

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False)
    print(f"Saved combined CSV: {output}")

    if args.write_markdown:
        md_path = output.with_suffix(".md")
        try:
            md_path.write_text(combined.to_markdown(index=False), encoding="utf-8")
        except ImportError:
            md_path.write_text(combined.to_string(index=False), encoding="utf-8")
        print(f"Saved combined Markdown: {md_path}")

    preview_cols = [
        c
        for c in ["source_label", "source_rank", "model", "foreground_mIoU", "weed_iou", "crop_iou", "mean_ms", "fps_mean", "threads"]
        if c in combined.columns
    ]
    print(combined[preview_cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
