#!/usr/bin/env python3
"""Draw the summary figures from a results/ tree produced by run_evaluation.sh.

This reads only the standard files the evaluation writes:

    results/<result_name>/accuracy/accuracy_summary.csv
    results/<result_name>/accuracy/confusion_matrices/<model_id>_<split>_<HxW>.csv
    results/<result_name>/latency/latency_summary.csv          (or latency_cpu/)
    results/<result_name>/training/<model_id>/epoch_metrics.csv (or training_log.csv)

and writes three figures into results/_figures/:

    1. training convergence (train/val loss per model, one grid per dataset)
    2. confusion matrices of the proposed family (one grid per dataset)
    3. cross-dataset accuracy vs Pi/CPU frame rate (bars = avg mIoU, line = avg FPS)

The expected model list comes from the experiment configs, so anything that was
not trained or not evaluated is reported as MISSING DATA instead of being skipped
silently. A figure that cannot be completed (for example the cross-dataset chart
when only one dataset has been evaluated) is skipped with a clear message.

Run it directly (python make_figures.py) or let run_evaluation.sh call it.
"""

from __future__ import annotations

import csv
import glob
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
# Defaults to this folder's results/. Point RESULTS_DIR elsewhere to read another run.
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results")).resolve()
OUT_DIR = RESULTS / "_figures"

# Each dataset maps to its experiment-config folders. Group is read from the folder.
DATASETS = {
    "weedsgalore": {
        "label": "WeedsGalore",
        "config_dirs": [
            ("baseline", "configs/experiments/baselines"),
            ("proposed", "configs/experiments/proposed"),
        ],
    },
    "phenobench": {
        "label": "PhenoBench",
        "config_dirs": [
            ("baseline", "configs/experiments/baselines_phenobench"),
            ("proposed", "configs/experiments/proposed_phenobench"),
        ],
    },
}

BASELINE_NAMES = {
    "lightm_unet_agri": "LightM-UNet",
    "lmcsnet_agri": "LMCSNet",
    "egcm_unet_agri": "EGCM-UNet",
    "milioto_bonnet_agri": "Milioto-Bonnet",
    "frontiers_attention_lite": "Frontiers",
    "hctnet_agri": "HCTNet",
    "reslmffnet_agri": "ResLMFFNet",
    "stdc_seg_agri": "STDC-Seg",
    "ddrnet_slim_agri": "DDRNet-Slim",
    "pidnet_s_agri": "PIDNet-S",
    "pp_liteseg_agri": "PP-LiteSeg",
    "bisenetv2_agri": "BiSeNetV2",
    "fast_scnn_agri": "Fast-SCNN",
}

PROPOSED_NAMES = {
    "h_h1micro_refine": "H1m_refine",
    "i_h2refine_nomamba": "H2refine_nomamba",
    "j_h1micro_nomamba": "H1m_nomamba",
    "k_h1micro_h32mamba": "H1m-H32_mamba",
    "l_h1micro_h16mamba": "H1m-H16_mamba",
}

PROPOSED_COLOR = "#d1582e"
BASELINE_COLOR = "#5aa469"
FPS_COLOR = "#6a3d9a"

missing: list[str] = []


def flag(message: str) -> None:
    missing.append(message)
    print(f"[MISSING DATA] {message}")


def display_name(model_id: str, group: str, variant: str | None) -> str:
    if group == "proposed":
        if variant and variant in PROPOSED_NAMES:
            return PROPOSED_NAMES[variant]
        for key, name in PROPOSED_NAMES.items():
            if key in model_id:
                return name
        return model_id
    for key, name in BASELINE_NAMES.items():
        if model_id.startswith(key):
            return name
    return model_id


def load_expected(dataset: str) -> list[dict]:
    """Read the experiment configs and return the models we expect to find."""
    models: list[dict] = []
    for group, rel in DATASETS[dataset]["config_dirs"]:
        config_dir = ROOT / rel
        for cfg_path in sorted(config_dir.glob("*.yaml")):
            with cfg_path.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            result_name = str(cfg.get("dataset", {}).get("result_name", "")).strip().strip("/")
            for model in cfg.get("models", []):
                variant = (model.get("model_kwargs") or {}).get("variant")
                models.append(
                    {
                        "group": group,
                        "model_id": model["model_id"],
                        "result_name": result_name,
                        "variant": variant,
                        "display": display_name(model["model_id"], group, variant),
                    }
                )
    return models


def _row_for_model(path: Path, model_id: str) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in reversed(rows):
        if row.get("model") == model_id:
            return row
    return rows[-1] if rows else None


def accuracy_row(result_name: str, model_id: str) -> dict | None:
    return _row_for_model(RESULTS / result_name / "accuracy" / "accuracy_summary.csv", model_id)


def latency_row(result_name: str, model_id: str) -> dict | None:
    for sub in ("latency", "latency_cpu"):
        row = _row_for_model(RESULTS / result_name / sub / "latency_summary.csv", model_id)
        if row is not None:
            return row
    return None


def epoch_curve(result_name: str, model_id: str) -> tuple[list[float], list[float], list[float]] | None:
    base = RESULTS / result_name / "training" / model_id
    path = base / "epoch_metrics.csv"
    if not path.exists():
        path = base / "training_log.csv"
    if not path.exists():
        return None
    epochs, train_loss, val_loss = [], [], []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                e = float(row["epoch"])
                t = float(row["train_loss"])
                v = float(row["val_loss"])
            except (KeyError, ValueError):
                continue
            epochs.append(e)
            train_loss.append(t)
            val_loss.append(v)
    return (epochs, train_loss, val_loss) if epochs else None


def confusion_matrix(result_name: str, model_id: str):
    folder = RESULTS / result_name / "accuracy" / "confusion_matrices"
    hits = sorted(glob.glob(str(folder / f"{model_id}_*.csv")))
    if not hits:
        return None
    rows = []
    with open(hits[0], "r", newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            rows.append(row)
    # First row and first column are class labels.
    data = [[float(v) for v in r[1:]] for r in rows[1:] if len(r) > 1]
    return data or None


def fnum(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> int:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib/numpy are not installed; cannot draw figures. Install them and re-run.")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    collected: dict[str, dict] = {}

    for dataset in DATASETS:
        label = DATASETS[dataset]["label"]
        expected = load_expected(dataset)
        if not expected:
            flag(f"{label}: no experiment configs found")
            continue

        acc, lat, curves, confusions = {}, {}, {}, {}
        for m in expected:
            mid, rn = m["model_id"], m["result_name"]
            a = accuracy_row(rn, mid)
            l = latency_row(rn, mid)
            c = epoch_curve(rn, mid)
            cm = confusion_matrix(rn, mid)
            if a is None:
                flag(f"{label}/{m['display']}: no accuracy_summary.csv (train + evaluate this model)")
            else:
                acc[m["display"]] = a
            if l is None:
                flag(f"{label}/{m['display']}: no latency_summary.csv (run latency evaluation)")
            else:
                lat[m["display"]] = l
            if c is None:
                flag(f"{label}/{m['display']}: no training epoch metrics")
            else:
                curves[m["display"]] = c
            if cm is not None:
                confusions[m["display"]] = cm
        collected[dataset] = {
            "label": label,
            "expected": expected,
            "acc": acc,
            "lat": lat,
            "curves": curves,
            "confusions": confusions,
        }

        # ---- Figure 1: training convergence grid ----
        ordered = [m["display"] for m in expected if m["display"] in curves]
        if ordered:
            n = len(ordered)
            cols = 4 if n > 6 else min(n, 3)
            rows = (n + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.6 * rows), squeeze=False)
            for idx, name in enumerate(ordered):
                ax = axes[idx // cols][idx % cols]
                ep, tr, vl = curves[name]
                ax.plot(ep, tr, color="#3274a1", linewidth=1.3, label="train")
                ax.plot(ep, vl, color="#e07b39", linewidth=1.3, label="val")
                ax.set_title(name, fontsize=9)
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.25)
            for j in range(n, rows * cols):
                axes[j // cols][j % cols].axis("off")
            axes[0][0].legend(fontsize=7, loc="upper right")
            fig.suptitle(f"{label}: training and validation loss", fontsize=12)
            fig.supxlabel("epoch", fontsize=9)
            fig.supylabel("loss", fontsize=9)
            fig.tight_layout(rect=(0.02, 0.02, 1, 0.97))
            out = OUT_DIR / f"f_training_convergence_{dataset}.png"
            fig.savefig(out, dpi=200)
            plt.close(fig)
            print(f"[OK] wrote {out.relative_to(ROOT)}")
        else:
            flag(f"{label}: no training curves available; skipping convergence figure")

        # ---- Figure 2: confusion matrices of the proposed family ----
        prop = [m["display"] for m in expected if m["group"] == "proposed" and m["display"] in confusions]
        if prop:
            n = len(prop)
            fig, axes = plt.subplots(1, n, figsize=(2.7 * n, 2.9), squeeze=False)
            classes = ["bg", "crop", "weed"]
            for idx, name in enumerate(prop):
                ax = axes[0][idx]
                cm = np.array(confusions[name], dtype=float)
                norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1e-9)
                im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
                ax.set_xticks(range(len(classes)), classes, fontsize=7)
                ax.set_yticks(range(len(classes)), classes, fontsize=7)
                ax.set_title(name, fontsize=8)
                for i in range(norm.shape[0]):
                    for j in range(norm.shape[1]):
                        ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                                color="white" if norm[i, j] > 0.5 else "black", fontsize=7)
            fig.suptitle(f"{label}: row-normalised confusion (proposed family)", fontsize=11)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            out = OUT_DIR / f"f_confusion_{dataset}.png"
            fig.savefig(out, dpi=200)
            plt.close(fig)
            print(f"[OK] wrote {out.relative_to(ROOT)}")
        else:
            flag(f"{label}: no proposed-family confusion matrices; skipping confusion figure")

    # ---- Figure 3: cross-dataset accuracy vs frame rate ----
    if len(collected) < 2:
        flag("Cross-dataset accuracy/FPS figure needs both datasets evaluated; skipping it.")
    else:
        names: list[str] = []
        for m in collected["weedsgalore"]["expected"]:
            if m["display"] not in names:
                names.append(m["display"])
        groups = {m["display"]: m["group"] for d in collected.values() for m in d["expected"]}

        rows = []
        for name in names:
            mious, fpss = [], []
            ok = True
            for d in collected.values():
                a = d["acc"].get(name)
                l = d["lat"].get(name)
                miou = fnum(a.get("mIoU")) if a else None
                fps = fnum(l.get("fps_mean")) if l else None
                if miou is None or fps is None:
                    ok = False
                    break
                mious.append(miou)
                fpss.append(fps)
            if ok:
                rows.append((name, sum(mious) / len(mious), sum(fpss) / len(fpss), groups.get(name, "baseline")))
            else:
                flag(f"Cross-dataset chart: {name} is incomplete on one dataset; left out of the chart")

        if len(rows) < 2:
            flag("Cross-dataset chart: not enough complete models; skipping it.")
        else:
            rows.sort(key=lambda r: r[1], reverse=True)
            labels = [r[0] for r in rows]
            avg_miou = [r[1] for r in rows]
            avg_fps = [r[2] for r in rows]
            colors = [PROPOSED_COLOR if r[3] == "proposed" else BASELINE_COLOR for r in rows]

            x = np.arange(len(labels))
            fig, ax1 = plt.subplots(figsize=(max(9, 0.62 * len(labels)), 5.2))
            bars = ax1.bar(x, avg_miou, color=colors, width=0.62, zorder=2)
            lo = min(avg_miou)
            ax1.set_ylim(max(0.0, lo - 0.05), min(1.0, max(avg_miou) + 0.03))
            ax1.set_ylabel("Average mIoU (WeedsGalore + PhenoBench)")
            ax1.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
            ax1.grid(axis="y", alpha=0.25, zorder=0)

            ax2 = ax1.twinx()
            ax2.plot(x, avg_fps, color=FPS_COLOR, marker="o", linewidth=1.8, zorder=3)
            ax2.set_ylabel("Average frames per second", color=FPS_COLOR)
            ax2.tick_params(axis="y", labelcolor=FPS_COLOR)

            from matplotlib.patches import Patch
            from matplotlib.lines import Line2D
            ax1.legend(
                handles=[
                    Patch(color=PROPOSED_COLOR, label="Proposed"),
                    Patch(color=BASELINE_COLOR, label="Baseline"),
                    Line2D([0], [0], color=FPS_COLOR, marker="o", label="Avg FPS"),
                ],
                loc="upper right", fontsize=8,
            )
            ax1.set_title("Cross-dataset accuracy and frame rate")
            fig.tight_layout()
            out = OUT_DIR / "f_crossdataset_acc_fps.png"
            fig.savefig(out, dpi=200)
            plt.close(fig)
            print(f"[OK] wrote {out.relative_to(ROOT)}")

    print()
    if missing:
        print(f"Done with {len(missing)} missing-data note(s) above. Figures use whatever was available.")
    else:
        print("Done. All expected models were found; every figure was drawn.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
