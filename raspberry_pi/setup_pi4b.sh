#!/usr/bin/env bash
#
# Set up the Raspberry Pi 4B for the edge latency benchmark. Run it from the
# repository root after copying the project (and your trained checkpoints) onto
# the Pi:
#
#   bash raspberry_pi/setup_pi4b.sh
#
# It installs system packages, creates a .venv at the repository root with a
# CPU build of PyTorch, installs the Pi requirements, and checks that a model
# imports and runs. Use Raspberry Pi OS 64-bit (aarch64).
#
set -euo pipefail

# Move to the repository root (the parent of this script's folder).
cd "$(dirname "$0")/.."

echo "== Raspberry Pi 4B setup =="
echo "Architecture: $(uname -m)  Bits: $(getconf LONG_BIT)"
if [[ "$(uname -m)" != "aarch64" || "$(getconf LONG_BIT)" != "64" ]]; then
  echo "[ERROR] This expects Raspberry Pi OS 64-bit (aarch64). Install the 64-bit OS and retry."
  exit 1
fi

sudo apt update
sudo apt install -y \
  git rsync htop time unzip \
  python3-full python3-venv python3-pip python3-dev \
  build-essential cmake pkg-config \
  libopenblas-dev libjpeg-dev zlib1g-dev libtiff-dev libpng-dev \
  libgl1 libglib2.0-0

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

echo "== Installing CPU PyTorch =="
if ! python -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu; then
  echo "[WARN] CPU wheel index failed; trying plain PyPI."
  python -m pip install --no-cache-dir torch torchvision
fi

echo "== Installing project dependencies =="
if ! python -m pip install --no-cache-dir --prefer-binary -r requirements-rpi4b.txt; then
  echo "[WARN] pip install failed. If OpenCV was the cause, use the system package instead:"
  echo "  sudo apt install -y python3-opencv"
  echo "  rm -rf .venv && python3 -m venv --system-site-packages .venv"
  echo "  source .venv/bin/activate && python -m pip install --upgrade pip setuptools wheel"
  echo "  python -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu"
  echo "  python -m pip install --no-cache-dir --prefer-binary -r requirements-rpi4b.txt"
  exit 1
fi

echo "== Verifying the install =="
python - <<'PY'
import torch
from models.model_registry import get_model
m = get_model("proposed_tradeoff_fusion", 3, 5, pretrained=False,
              model_kwargs={"variant": "l_h1micro_h16mamba"})
out = m(torch.randn(1, 5, 256, 256))
print("torch", torch.__version__, "| forward OK", tuple(out.shape))
PY

echo
echo "[OK] Pi setup complete. Activate with: source .venv/bin/activate"
echo "Then run the latency benchmark: bash raspberry_pi/run_pi_benchmark.sh"
