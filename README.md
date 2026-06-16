# Crop and Weed Segmentation on CPU-Based Edge Devices

This is the code for our undergraduate thesis on crop and weed segmentation for low-power
edge hardware. The task is three-class semantic segmentation, where every pixel is labelled
background, crop, or weed, at 256x256 input resolution. The goal is not only accuracy but
also running the model on a CPU device such as a Raspberry Pi 4B, so each model is judged on
both segmentation quality and inference latency.

We compare two groups of models on two datasets:

- **Datasets.** WeedsGalore (multispectral UAV imagery of maize, five bands: R, G, B, red-edge,
  near-infrared) and PhenoBench (RGB field imagery of sugar beet). Both are mapped to the same
  three classes so the same models and metrics apply to each.
- **Models.** Thirteen baseline segmentation networks (accuracy-oriented, balanced, and
  real-time designs) and a family of five proposed models. The proposed family is a compact
  CNN design that places lightweight Mamba-style context at low resolution and recovers
  boundary detail with a small high-resolution refinement path, without a heavy decoder.
- **Hardware.** Training runs on a GPU. Latency is measured on an x86 CPU and on a Raspberry
  Pi 4B, because a model that scores well on a GPU can still be too slow on the device that
  actually goes to the field.

Everything here is set up so you can install the environment once, prepare a dataset, train,
evaluate, and see the results, on your own machine, without touching our copy of the project.

## What is in here

```
README.md                 you are reading it
setup.sh                  one command to create the environment and check the install
run_training.sh           train the models (one entry point)
run_evaluation.sh         evaluate accuracy + latency and draw the figures (one entry point)
make_figures.py           builds the summary figures from a results/ folder
configs/                  dataset definitions and one experiment file per model
  datasets/               what each dataset is (classes, bands, label mapping)
  experiments/            the 13 baselines + 5 proposed, for WeedsGalore and PhenoBench
models/                   model code, split into baselines/, proposed/, and shared extra/
data_pipeline/            data loading, label remapping, augmentation, metrics inputs
utils/                    training engine, evaluation engine, losses, metrics
benchmark/                the train / evaluate / latency scripts the entry points call
scripts/                  organize_raw_datasets.py (data prep) and the leaderboard builder
raspberry_pi/             Raspberry Pi setup and latency benchmark
data/                     put prepared datasets here (empty; ignored by git)
checkpoints/              trained weights land here (empty; ignored by git)
results/                  metrics, leaderboards, and figures land here (empty; ignored by git)
Defended Results/         the results we actually obtained and defended (read-only reference)
```

## Setup in one go

You need conda or mamba (Miniforge is fine). From this folder:

```bash
bash setup.sh
```

This creates the `cpu-agri-seg-cuda` environment, installs PyTorch and the rest, and runs a
quick check that builds a model and does a forward pass. If you are on a machine with no GPU
and only want to evaluate, use the CPU environment instead:

```bash
ENV_FILE=environment.cpu.yml bash setup.sh
```

Then activate it:

```bash
conda activate cpu-agri-seg-cuda     # or cpu-agri-seg-cpu
```

If you do not use conda, the same packages are listed in `requirements.txt`
(`requirements.cuda.txt` for CUDA wheels) and you can `pip install -r requirements.txt`
into a Python 3.12 environment.

## Where the dataset goes

The pipeline reads prepared data from `data/<dataset_name>/` at the root of this folder, laid
out like this:

```
data/<dataset_name>/
  train/images/   train/masks/
  val/images/     val/masks/
  test/images/    test/masks/
```

The folder name must match the `dataset_name` in the dataset config. Two files control the
wiring:

- `configs/datasets/<name>.yaml` describes the dataset itself: `num_classes`, `class_names`,
  `band_order`, `input_channels`, and `label_mapping` (how raw mask IDs collapse to background,
  crop, weed). The two we use are `weedsgalore_3class` and `phenobench_3class`.
- each experiment file in `configs/experiments/...` points at a dataset with
  `dataset.dataset_config: <name>` and sets `dataset.result_name`, which is the path under
  `results/` where that model's output is written.

The scripts look in `data/` by default. If your data lives somewhere else, pass
`--data-root /path/to/data` to the underlying `benchmark/` scripts.

## Get the benchmark data and reproduce our results

1. Download the datasets from their official sources and unpack them under `data_raw/`:
   WeedsGalore (Celikkan et al., 2025) and PhenoBench (https://www.phenobench.org). Put them
   in `data_raw/weedsgalore` and `data_raw/phenobench`.

2. Convert them into the `data/` layout above. The organizer keeps the official label IDs and
   the split convention we used (for PhenoBench the official validation set becomes our test
   set, because the official test masks are not public):

   ```bash
   python scripts/organize_raw_datasets.py weedsgalore --raw-root data_raw/weedsgalore --out data/weedsgalore
   python scripts/organize_raw_datasets.py phenobench  --raw-root data_raw/phenobench  --out data/phenobench
   ```

   Check a prepared split through the real loader:

   ```bash
   python benchmark/sanity_check_dataset.py --dataset-config weedsgalore_3class --split train --height 256 --width 256
   ```

3. Train. This walks every experiment config and trains it with the same recipe used for the
   thesis. Training resumes from the last checkpoint if it is interrupted, and skips models
   that already finished.

   ```bash
   bash run_training.sh                       # both datasets, baselines + proposed
   # or narrow it down:
   DATASET=weedsgalore GROUP=proposed bash run_training.sh
   ```

   Weights are written to `checkpoints/`, training logs to `results/<...>/training/`.

4. Evaluate and draw the figures. Accuracy runs on GPU by default; latency runs on CPU.

   ```bash
   bash run_evaluation.sh
   ```

   This writes per-model accuracy and latency under `results/<dataset>/...`, a leaderboard
   per dataset under `results/<dataset>/summary/`, and three figures under `results/_figures/`:
   the training-convergence grid, the confusion matrices of the proposed family, and the
   cross-dataset accuracy-vs-frame-rate chart. If a model was not trained or not evaluated, the
   run prints a `[MISSING DATA]` line for it and still draws whatever it can. The cross-dataset
   chart needs every model on both datasets, so it is skipped (with a message) until both are
   complete.

Useful switches for both scripts: `DATASET=weedsgalore|phenobench|both`,
`GROUP=baselines|proposed|both`, `MODELS=<model_id>`, and `DRY_RUN=1` to print the commands
without running anything. `run_evaluation.sh` also takes `MODE=accuracy|latency|both`,
`THREADS`, and `FIGURES=0` to skip plotting.

## Use your own dataset

The pipeline is config-driven, so a new dataset does not need new code:

1. Prepare your images and masks as `data/<name>/{train,val,test}/{images,masks}`.
2. Copy one of the files in `configs/datasets/` to `configs/datasets/<name>.yaml` and edit
   `dataset_name`, `num_classes`, `class_names`, `band_order`, `input_channels`, and
   `label_mapping` to match your data.
3. Copy an experiment file from `configs/experiments/` to a new one, set
   `dataset.dataset_config: <name>` and a fresh `dataset.result_name`.
4. Run `run_training.sh` and `run_evaluation.sh` as above.

## Raspberry Pi benchmark

The Pi numbers in the thesis are CPU latency at four threads. To repeat them, copy this folder
and your trained `checkpoints/` onto a Raspberry Pi 4B running the 64-bit OS, then:

```bash
bash raspberry_pi/setup_pi4b.sh        # installs a CPU PyTorch venv from requirements-rpi4b.txt
bash raspberry_pi/run_pi_benchmark.sh  # CPU, 4 threads, batch size 1
```

The benchmark reuses the same evaluation pipeline with the edge settings, so the results land
in the same `results/` layout. Our own Pi measurements and the edge-evaluation report are in
`Defended Results/raspberry_pi/`.

## Defended Results

This folder holds the results we obtained and defended, kept separate from anything you
generate:

- `full_results/` the complete `results/` tree from our runs (per-model accuracy, latency,
  training logs, confusion matrices, and leaderboards for both datasets).
- `figures/` the figures from the thesis (per-class IoU, confusion matrices, training
  convergence, the accuracy-latency Pareto view, and the cross-dataset accuracy/FPS chart).
- `metrics/` the consolidated inference CSVs that are the source of the reported numbers, plus
  the Raspberry Pi result notes.
- `eda/` dataset statistics: class balance, split sizes, and the related tables and figures.
- `raspberry_pi/` the Pi evaluation outputs and the edge-evaluation report.
- `qualitative/` example predictions on both datasets.

A note on naming: our defended PhenoBench runs were saved with a `_pheno_ft256` suffix, while
the configs in this release write to a cleaner `_ft256` path. The numbers are the same; only
the output folder name differs. When you retrain, your results will use the config paths.

## Notes and limits

- All models are trained and evaluated at 256x256.
- Each model is one trained checkpoint on fixed splits, so the small differences within the
  proposed family are a stable band rather than statistically separated values.
- The task is three classes (background, crop, weed); it does not separate weed species.
- The proposed family is reported as five options rather than one winner. Which one to prefer
  depends on whether you care most about weed accuracy, overall accuracy, or the lowest edge
  latency.
