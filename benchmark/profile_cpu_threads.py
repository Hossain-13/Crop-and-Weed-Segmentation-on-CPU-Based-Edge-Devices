"""Run a small latency sweep over CPU thread counts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.logging_utils import append_history, log_script_start
from data_pipeline.constants import NUM_CLASSES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="lraspp_mobilenetv3_large")
    p.add_argument("--threads", default="1,2,4,8")
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--input-channels", type=int, default=5)
    p.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--runs", type=int, default=20)
    return p.parse_args()


def main():
    args = parse_args()
    log_script_start("profile_cpu_threads.py", args)
    for threads in [int(x.strip()) for x in args.threads.split(",") if x.strip()]:
        cmd = [
            sys.executable,
            "benchmark/benchmark_latency_cpu.py",
            "--model",
            args.model,
            "--height",
            str(args.height),
            "--width",
            str(args.width),
            "--input-channels",
            str(args.input_channels),
            "--num-classes",
            str(args.num_classes),
            "--threads",
            str(threads),
            "--warmup",
            str(args.warmup),
            "--runs",
            str(args.runs),
        ]
        print(" ".join(cmd))
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
    append_history(f"profile_cpu_threads.py completed thread sweep for {args.model}: {args.threads}")


if __name__ == "__main__":
    main()
