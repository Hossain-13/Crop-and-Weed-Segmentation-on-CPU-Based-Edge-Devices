#!/usr/bin/env bash
#
# One-shot environment setup. Creates the conda environment and checks that the
# code imports and a model runs a forward pass, so you can train and evaluate
# without chasing dependencies.
#
#   bash setup.sh                          # GPU/training environment (default)
#   ENV_FILE=environment.cpu.yml bash setup.sh   # CPU-only machine
#
set -euo pipefail
cd "$(dirname "$0")"

ENV_FILE=${ENV_FILE:-environment.cuda.yml}

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Environment file '$ENV_FILE' not found." >&2
  exit 1
fi

if command -v mamba >/dev/null 2>&1; then
  CONDA=mamba
elif command -v conda >/dev/null 2>&1; then
  CONDA=conda
else
  echo "conda/mamba was not found on PATH."
  echo "Install Miniforge (https://github.com/conda-forge/miniforge) and run this again,"
  echo "or install the dependencies with: pip install -r requirements.txt"
  exit 1
fi

ENV_NAME=$(grep -m1 '^name:' "$ENV_FILE" | awk '{print $2}')
echo "Creating/updating conda environment '$ENV_NAME' from $ENV_FILE ..."
if ! "$CONDA" env create -f "$ENV_FILE" 2>/dev/null; then
  echo "Environment already exists; updating it instead."
  "$CONDA" env update -n "$ENV_NAME" -f "$ENV_FILE"
fi

echo
echo "Verifying the install ..."
"$CONDA" run -n "$ENV_NAME" python - <<'PY'
import torch
from models.model_registry import get_model
from data_pipeline.constants import CLASS_NAMES
model = get_model("proposed_tradeoff_fusion", 3, 5, pretrained=False,
                  model_kwargs={"variant": "l_h1micro_h16mamba"})
out = model(torch.randn(1, 5, 256, 256))
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("model build + forward OK, logits:", tuple(out.shape))
print("classes:", CLASS_NAMES)
PY

echo
echo "Environment '$ENV_NAME' is ready."
echo "Activate it with:  conda activate $ENV_NAME"
echo "Then prepare the data (see README), and run:  bash run_training.sh"
