#!/usr/bin/env bash
#
# Raspberry Pi 4B latency benchmark. This reuses the main evaluation pipeline
# with the edge settings used for the thesis: CPU device, 4 threads, batch size
# 1. It measures inference latency for the trained models and writes the same
# results/ layout as a desktop run.
#
# Prerequisites: bash raspberry_pi/setup_pi4b.sh has been run, and your trained
# best.pth checkpoints are present under checkpoints/.
#
#   bash raspberry_pi/run_pi_benchmark.sh                  # latency for both datasets
#   DATASET=weedsgalore bash raspberry_pi/run_pi_benchmark.sh
#   MODE=both bash raspberry_pi/run_pi_benchmark.sh        # also measure accuracy on the Pi
#
set -euo pipefail

# Run from the repository root.
cd "$(dirname "$0")/.."

# Use the Pi virtual environment created by setup_pi4b.sh unless told otherwise.
PYTHON_BIN=${PYTHON_BIN:-.venv/bin/python}
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[WARN] $PYTHON_BIN not found; falling back to 'python'. Run setup_pi4b.sh first for a clean venv."
  PYTHON_BIN=python
fi
export PYTHON_BIN

MODE=${MODE:-latency} \
LAT_DEVICE=cpu \
ACC_DEVICE=${ACC_DEVICE:-cpu} \
THREADS=${THREADS:-4} \
WARMUP=${WARMUP:-10} \
RUNS=${RUNS:-50} \
FIGURES=${FIGURES:-0} \
LEADERBOARDS=${LEADERBOARDS:-1} \
DATASET=${DATASET:-both} \
GROUP=${GROUP:-both} \
bash run_evaluation.sh

echo
echo "Pi latency results are under results/<dataset>/.../latency/ and the leaderboards in results/<dataset>/summary/."
