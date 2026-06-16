#!/usr/bin/env bash
#
# Evaluate the trained models and draw the summary figures. This is the single
# evaluation entry point. For each model it measures segmentation accuracy and
# inference latency, builds a leaderboard per dataset, and then produces the
# training-convergence grid, the confusion matrices, and the cross-dataset
# accuracy/FPS chart. Anything that is missing is reported, not silently ignored.
#
# Accuracy runs on GPU by default (fast); latency runs on CPU (the deployment
# target). On the Raspberry Pi, run this with MODE=latency THREADS=4 (see
# raspberry_pi/run_pi_benchmark.sh).
#
# Examples:
#   bash run_evaluation.sh                                  # both datasets, accuracy + latency, figures
#   DATASET=weedsgalore bash run_evaluation.sh
#   MODE=latency LAT_DEVICE=cpu THREADS=4 FIGURES=0 bash run_evaluation.sh   # latency only (e.g. on the Pi)
#   DRY_RUN=1 bash run_evaluation.sh                        # print the commands, run nothing
#
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN=${PYTHON_BIN:-python}

DATASET=${DATASET:-both}          # weedsgalore | phenobench | both
GROUP=${GROUP:-both}              # baselines | proposed | both
MODE=${MODE:-both}                # accuracy | latency | both
ACC_DEVICE=${ACC_DEVICE:-cuda}    # device for accuracy (cuda is faster; cpu also works)
LAT_DEVICE=${LAT_DEVICE:-cpu}     # device for latency (cpu is the reported target)
THREADS=${THREADS:-8}             # CPU threads for latency (use 4 on the Raspberry Pi)
WARMUP=${WARMUP:-30}
RUNS=${RUNS:-100}
SPLIT=${SPLIT:-test}
BATCH_SIZE=${BATCH_SIZE:-1}
MODELS=${MODELS:-}
FIGURES=${FIGURES:-1}             # set 0 to skip figure generation
LEADERBOARDS=${LEADERBOARDS:-1}   # set 0 to skip leaderboard CSVs
DRY_RUN=${DRY_RUN:-0}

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

common=(
  --mode "$MODE"
  --split "$SPLIT"
  --checkpoint-selection best
  --accuracy-device "$ACC_DEVICE"
  --latency-device "$LAT_DEVICE"
  --threads "$THREADS"
  --warmup "$WARMUP"
  --runs "$RUNS"
  --batch-size "$BATCH_SIZE"
)
[[ -n "$MODELS" ]] && common+=(--models "$MODELS")
[[ "$DRY_RUN" == "1" ]] && common+=(--dry-run)

echo "Evaluating: dataset=$DATASET group=$GROUP mode=$MODE acc=$ACC_DEVICE lat=$LAT_DEVICE threads=$THREADS"
echo

status=0
for ds in "${datasets[@]}"; do
  for dir in $(config_dirs "$ds" "$GROUP"); do
    while IFS= read -r cfg; do
      echo "================================================================================"
      echo "EVALUATE  $cfg"
      echo "================================================================================"
      if ! "$PYTHON_BIN" benchmark/evaluate_from_config.py --experiment-config "$cfg" "${common[@]}"; then
        status=1
      fi
    done < <(find "$dir" -maxdepth 1 -type f -name '*.yaml' | sort)
  done
done

if [[ "$LEADERBOARDS" == "1" && "$DRY_RUN" != "1" ]]; then
  echo
  echo "Building leaderboards..."
  for ds in "${datasets[@]}"; do
    if [[ "$ds" == "weedsgalore" ]]; then
      "$PYTHON_BIN" scripts/build_reworked_leaderboards.py --scope all || status=1
    else
      "$PYTHON_BIN" scripts/build_reworked_leaderboards.py --scope all \
        --baseline-config-dir configs/experiments/baselines_phenobench \
        --proposed-config-dir configs/experiments/proposed_phenobench \
        --output-dir results/phenobench_3class/summary || status=1
    fi
  done
fi

if [[ "$FIGURES" == "1" && "$DRY_RUN" != "1" ]]; then
  echo
  echo "Drawing summary figures..."
  "$PYTHON_BIN" make_figures.py || status=1
fi

echo
if [[ "$status" -ne 0 ]]; then
  echo "Evaluation finished with warnings. Check the messages above for missing models or data."
else
  echo "Evaluation finished. Figures are in results/_figures/ and leaderboards in results/<dataset>/summary/."
fi
exit "$status"
