#!/usr/bin/env bash
#
# Train the crop-and-weed segmentation models on WeedsGalore and/or PhenoBench.
# This is the single training entry point. It walks the experiment configs and
# trains each one with the same engine and recipe used for the thesis results.
#
# Everything is written under this folder's results/ and checkpoints/, so it
# never touches any other copy of the project.
#
# Examples:
#   bash run_training.sh                              # both datasets, baselines + proposed
#   DATASET=weedsgalore bash run_training.sh          # WeedsGalore only
#   GROUP=proposed bash run_training.sh               # proposed family only
#   MODELS=proposed_tradeoff_fusion_l_h1micro_h16mamba_ft256 DATASET=weedsgalore GROUP=proposed bash run_training.sh
#   DRY_RUN=1 bash run_training.sh                    # print the commands, run nothing
#
set -euo pipefail
cd "$(dirname "$0")"

# Use PYTHON_BIN if you want a specific interpreter; otherwise the active env's python.
PYTHON_BIN=${PYTHON_BIN:-python}

DATASET=${DATASET:-both}          # weedsgalore | phenobench | both
GROUP=${GROUP:-both}              # baselines | proposed | both
MODELS=${MODELS:-}                # optional model_id filter passed through to the trainer
EPOCHS=${EPOCHS:-}                # optional override of the configured epoch count
DRY_RUN=${DRY_RUN:-0}
STOP_ON_FAILURE=${STOP_ON_FAILURE:-0}

config_dirs() {
  local ds="$1" grp="$2"
  case "$ds" in
    weedsgalore)
      [[ "$grp" == "baselines" || "$grp" == "both" ]] && echo "configs/experiments/baselines"
      [[ "$grp" == "proposed"  || "$grp" == "both" ]] && echo "configs/experiments/proposed"
      ;;
    phenobench)
      [[ "$grp" == "baselines" || "$grp" == "both" ]] && echo "configs/experiments/baselines_phenobench"
      [[ "$grp" == "proposed"  || "$grp" == "both" ]] && echo "configs/experiments/proposed_phenobench"
      ;;
  esac
}

case "$DATASET" in
  weedsgalore) datasets=(weedsgalore) ;;
  phenobench)  datasets=(phenobench) ;;
  both)        datasets=(weedsgalore phenobench) ;;
  *) echo "DATASET must be weedsgalore, phenobench, or both" >&2; exit 2 ;;
esac

extra=()
[[ -n "$MODELS" ]] && extra+=(--models "$MODELS")
[[ -n "$EPOCHS" ]] && extra+=(--epochs "$EPOCHS")
[[ "$DRY_RUN" == "1" ]] && extra+=(--dry-run)

echo "Training: dataset=$DATASET group=$GROUP dry_run=$DRY_RUN"
echo

status=0
for ds in "${datasets[@]}"; do
  for dir in $(config_dirs "$ds" "$GROUP"); do
    while IFS= read -r cfg; do
      echo "================================================================================"
      echo "TRAIN  $cfg"
      echo "================================================================================"
      if ! "$PYTHON_BIN" benchmark/train_from_config.py --experiment-config "$cfg" "${extra[@]}"; then
        status=1
        [[ "$STOP_ON_FAILURE" == "1" ]] && { echo "Stopping after failure on $cfg" >&2; exit 1; }
      fi
    done < <(find "$dir" -maxdepth 1 -type f -name '*.yaml' | sort)
  done
done

if [[ "$status" -ne 0 ]]; then
  echo "Finished with one or more training failures. Re-run to resume from the last checkpoint."
else
  echo "Training finished. Next: bash run_evaluation.sh"
fi
exit "$status"
