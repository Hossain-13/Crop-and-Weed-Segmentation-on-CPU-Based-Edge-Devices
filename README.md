# Crop and Weed Segmentation on CPU-Based Edge Devices

This repository holds the full code and results for our undergraduate thesis. The project is
about telling crop, weed, and background apart in field images — pixel by pixel — using models
that are small and fast enough to run on a low-power CPU device such as a Raspberry Pi, instead
of relying on a GPU server in the field.

---

## What this project is about

**The problem.** Modern weed control wants to spray herbicide only where weeds actually are,
instead of blanket-spraying a whole field. To do that, a machine has to look at the ground and
decide, for every pixel, whether it is crop, weed, or bare soil/background. That is a *semantic
segmentation* problem. The catch is that the computer doing this often sits on the machine in
the field — a small, battery- or solar-powered device with a CPU and no big GPU. So a model
that is accurate but slow is useless here, and a model that is fast but inaccurate sprays the
wrong plants. The real question is: **how good can segmentation get while still running fast
enough on a CPU edge device?**

**What we did.** We framed the task as **three-class segmentation** — every pixel is labelled
*background*, *crop*, or *weed* — at a fixed 256×256 input size, and we measured every model on
two things at once: how accurate it is, and how fast it runs on a CPU. We evaluated on two very
different public datasets so the conclusions are not tied to one camera or one crop:

- **WeedsGalore** — multispectral drone imagery of maize. Each image has five bands: red,
  green, blue, red-edge, and near-infrared. The extra bands carry plant-health information that
  ordinary RGB cameras miss.
- **PhenoBench** — ordinary RGB field imagery of sugar beet, with dense, cluttered plants that
  make crop-versus-weed boundaries hard.

**What we compared.** We benchmarked **thirteen existing baseline networks** (a mix of
accuracy-first, balanced, and real-time designs from the segmentation literature) against a
**family of five models we propose**. Our proposed design is a compact CNN that adds a
lightweight, Mamba-style context mixer at *low* resolution (where it is cheap) and recovers fine
boundaries with a small high-resolution refinement path, instead of paying for a heavy decoder.
Crucially, our "Mamba" mixer is a CPU-friendly directional scan — it does **not** depend on the
fused CUDA `mamba-ssm` kernel — so the same model that trains on a GPU also runs on a Pi.

**What we measured it on.** Three platforms, kept deliberately separate because they answer
different questions:
- a **GPU** for training,
- an **x86 CPU** for desktop-class latency, and
- a **Raspberry Pi 4B (4 threads)** for true edge latency.

We keep these separate because — and this is one of the findings — **GPU speed does not predict
Raspberry Pi speed.** A model can look fast on a GPU and still be too slow on the device that
actually goes to the field.

**What we found (the honest version).** There is **no single winner**, and we do not claim one.
The five proposed models are reported as a family of trade-offs, because they lead under
different criteria:
- the **H1m refine** variant gives the best WeedsGalore accuracy,
- the **H1m-H16 mamba** variant gives the strongest weed recovery and best PhenoBench accuracy
  within the family, and
- the **H2refine nomamba** variant gives the lowest Raspberry Pi latency.

As a group, the proposed family is the only one that keeps a high accuracy bar *and* an
edge-feasible frame rate at the same time. Which specific variant you would pick in a real
deployment depends on your camera, your crop, and your timing budget — so we report results
**split by dataset and by hardware**, never fused into one ranking that would hide the
weed-class behaviour that matters most.

That, in short, is the thesis: a fair, reproducible benchmark of crop/weed segmentation under
real edge-CPU constraints, plus a small model family that holds up across both datasets and on
the Pi.

---

## How to use this repository

There are two reasons you might be here. Pick the one that fits you:

**A. You just want to see what we got.**
Open the **`Defended Results/`** folder. It contains every number, figure, and table we report
in the thesis — accuracy, latency, training curves, confusion matrices, the Raspberry Pi
measurements, and the dataset statistics — exactly as defended. You do not need to install
anything or run any code. Start with `Defended Results/figures/` and `Defended Results/metrics/`.

**B. You want to reproduce the work yourself.**
Then you will, in order: install the environment once, download and prepare a dataset, train the
models, and evaluate them. There are exactly **three commands** you run, and everything you
produce lands in *your own* `results/` and `checkpoints/` folders — nothing in this repo's
`Defended Results/` is touched or overwritten.

```bash
bash setup.sh            # 1. install everything, once
bash run_training.sh     # 2. train the models (after you've prepared a dataset — see below)
bash run_evaluation.sh   # 3. score accuracy + latency and draw the figures
```

The rest of this README walks through each of those, plus how to point the code at your data.
If a command ever fails because a dataset is not in place, the scripts say so clearly rather
than crashing silently.

> **Note on the folder name.** GitHub turns the spaces in the repository name into hyphens, so
> the clone URL is `Crop-and-Weed-Segmentation-on-CPU-Based-Edge-Devices`. The folder on disk
> keeps the readable name with spaces. Both refer to the same thing.

---

## What is in here

```
README.md                 the file you are reading — the only documentation you need
setup.sh                  one command: create the environment and verify the install
run_training.sh           one command: train the models
run_evaluation.sh         one command: evaluate accuracy + latency and draw the figures
make_figures.py           builds the summary figures from a results/ folder (called by run_evaluation.sh)

configs/
  datasets/               what each dataset is: classes, bands, label mapping
  experiments/            one config file per model: the 13 baselines + 5 proposed,
                          for WeedsGalore (baselines, proposed) and PhenoBench
                          (baselines_phenobench, proposed_phenobench)
models/
  baselines/              the 13 baseline networks, one file each
  proposed/               our proposed model family (all five variants live in one file)
  extra/                  shared building blocks the baselines reuse
  factories.py            maps a config key to the function that builds that model
  model_registry.py       the registry the pipeline looks models up in
data_pipeline/            data loading, label remapping, augmentation, normalisation
utils/                    the training engine, evaluation engine, losses, and metrics
benchmark/                the underlying train / evaluate / latency scripts the entry points call
scripts/                  organize_raw_datasets.py (data prep) + the leaderboard builder

data/                     put prepared datasets here     (starts empty; ignored by git)
checkpoints/              trained weights land here       (starts empty; ignored by git)
results/                  your metrics + figures land here (starts empty; ignored by git)

Defended Results/         OUR complete results, read-only — see the last section
```

The three empty folders (`data/`, `checkpoints/`, `results/`) are intentionally not tracked by
git, because datasets and weights are large and results are something you generate yourself.
They are created for you so the paths exist the moment you clone.

---

## Step 1 — Install the environment (once)

You need **conda** or **mamba** (Miniforge is the easiest way to get either). From inside this
folder, run:

```bash
bash setup.sh
```

This creates a conda environment called `cpu-agri-seg-cuda`, installs PyTorch and everything
else the code needs, and then runs a quick self-check that builds a model and pushes one tensor
through it. If that check prints success, your install is good and you never have to touch
dependencies again.

If your machine has **no GPU** and you only want to *evaluate* (not train), install the CPU
environment instead:

```bash
ENV_FILE=environment.cpu.yml bash setup.sh
```

Then activate whichever you installed:

```bash
conda activate cpu-agri-seg-cuda      # for training (GPU)
# or
conda activate cpu-agri-seg-cpu       # for CPU-only evaluation
```

> Not a conda user? The same packages are listed in `requirements.txt` (and
> `requirements.cuda.txt` for the CUDA build of PyTorch). Make a Python 3.12 environment and
> `pip install -r requirements.txt`.

---

## Step 2 — Get the data and put it in the right place

### Where the data goes

The code reads prepared data from `data/<dataset_name>/` at the root of this folder, in this
exact layout:

```
data/<dataset_name>/
  train/images/    train/masks/
  val/images/      val/masks/
  test/images/     test/masks/
```

`images/` holds the input pictures; `masks/` holds the label images (one mask per input, same
filename), where each pixel's value is its class. The folder name `<dataset_name>` **must match**
the `dataset_name` written inside the dataset config. Two files control all of this wiring, and
they are the files you edit if anything about the data changes:

- **`configs/datasets/<name>.yaml`** describes the dataset itself: `num_classes`, `class_names`,
  `band_order`, `input_channels`, and `label_mapping` (how the raw label IDs in the mask collapse
  into our three classes — background, crop, weed). The two we use are
  **`weedsgalore_3class`** and **`phenobench_3class`**.
- **each experiment file** in `configs/experiments/...` selects a dataset with the line
  `dataset.dataset_config: <name>` and sets `dataset.result_name`, which is the subfolder under
  `results/` where that model's output is written.

By default the scripts look in `data/`. If your data lives elsewhere, pass
`--data-root /path/to/data` to the `benchmark/` scripts.

### Downloading and preparing the two benchmark datasets

1. **Download** the datasets from their official sources and unpack them under `data_raw/`:
   - WeedsGalore (Celikkan et al., 2025) → `data_raw/weedsgalore`
   - PhenoBench (https://www.phenobench.org) → `data_raw/phenobench`

2. **Convert** them into the `data/` layout shown above. The organizer keeps the official label
   IDs and uses the same split convention we used in the thesis. (For PhenoBench, the official
   *validation* set becomes our *test* set, because the official test masks are not public.)

   ```bash
   python scripts/organize_raw_datasets.py weedsgalore --raw-root data_raw/weedsgalore --out data/weedsgalore
   python scripts/organize_raw_datasets.py phenobench  --raw-root data_raw/phenobench  --out data/phenobench
   ```

3. **Sanity-check** that a split loads correctly through the real data pipeline before you spend
   hours training:

   ```bash
   python benchmark/sanity_check_dataset.py --dataset-config weedsgalore_3class --split train --height 256 --width 256
   ```

   This prints the number of samples, the channel count, and the class balance. If it runs
   without error, your data is wired up correctly.

---

## Step 3 — Train

This walks through every experiment config and trains each model with the same recipe we used
for the thesis. Training **resumes** from the last checkpoint if it gets interrupted, and
**skips** any model that has already finished, so it is safe to re-run.

```bash
bash run_training.sh                              # everything: both datasets, baselines + proposed
```

You will usually want to narrow it down while you are getting started:

```bash
DATASET=weedsgalore GROUP=proposed bash run_training.sh   # just the proposed family on WeedsGalore
DATASET=phenobench  GROUP=baselines bash run_training.sh  # just the baselines on PhenoBench
DRY_RUN=1 bash run_training.sh                            # print the commands without running them
```

- Trained weights are written to **`checkpoints/`**.
- Training logs (including per-epoch loss/accuracy in `epoch_metrics.csv`) go to
  **`results/<dataset>/.../training/`**.

Useful switches: `DATASET=weedsgalore|phenobench|both`, `GROUP=baselines|proposed|both`,
`MODELS=<model_id>` to run just one model, `EPOCHS=<n>`, and `DRY_RUN=1`.

---

## Step 4 — Evaluate and draw the figures

This scores every trained model for **accuracy** (on GPU by default) and **CPU latency**, builds
a leaderboard per dataset, and draws the summary figures.

```bash
bash run_evaluation.sh
```

When it finishes you will have:

- per-model **accuracy** and **latency** under `results/<dataset>/.../accuracy/` and
  `.../latency/` (plus confusion matrices under `.../accuracy/confusion_matrices/`),
- a **leaderboard** per dataset under `results/<dataset>/summary/`, and
- three **figures** under `results/_figures/`:
  1. the training-convergence grid,
  2. the confusion matrices of the proposed family, and
  3. the cross-dataset accuracy-versus-frame-rate chart.

**About missing data.** If a model was not trained or not evaluated, the run prints a clear
`[MISSING DATA] <dataset>/<model_id>: ...` line and still draws whatever it can — it does not
crash. The cross-dataset chart needs *every* model on *both* datasets, so until both are
complete it is skipped with a message explaining why.

Useful switches: `MODE=accuracy|latency|both` (default both), `ACC_DEVICE`, `LAT_DEVICE`,
`THREADS`, `DATASET`, `GROUP`, `FIGURES=0` to skip plotting, and `DRY_RUN=1`.

---

## Use your own dataset

The pipeline is config-driven, so a new dataset needs **no new code** — just two config files:

1. Put your data in `data/<name>/{train,val,test}/{images,masks}` (Step 2 layout).
2. Copy a file in `configs/datasets/` to `configs/datasets/<name>.yaml` and edit `dataset_name`,
   `num_classes`, `class_names`, `band_order`, `input_channels`, and `label_mapping` to match
   your data.
3. Copy an experiment file in `configs/experiments/` to a new one, set
   `dataset.dataset_config: <name>`, and give it a fresh `dataset.result_name`.
4. Run `run_training.sh` and `run_evaluation.sh` as above.

---

## Raspberry Pi benchmark

The Pi numbers in the thesis are CPU latency at four threads, batch size one. To repeat them,
copy this folder **and your trained `checkpoints/`** onto a Raspberry Pi 4B running the 64-bit
OS, then:

```bash
bash raspberry_pi/setup_pi4b.sh        # installs a CPU-only PyTorch venv from requirements-rpi4b.txt
bash raspberry_pi/run_pi_benchmark.sh  # CPU, 4 threads, batch size 1
```

The Pi benchmark reuses the same evaluation pipeline with the edge settings, so its output lands
in the same `results/` layout as a desktop run. Our own Pi measurements and the edge-evaluation
report are in `Defended Results/raspberry_pi/`.

---

## The models, by name

**Proposed family (five variants).** All five live in `models/proposed/`. The repository keys on
the left are kept so every reported number can be traced back to the config that produced it; the
descriptive names on the right are what the thesis text uses.

| Repository key                  | Descriptive name   | What it changes                                    |
| ------------------------------- | ------------------ | -------------------------------------------------- |
| `..._h_h1micro_refine`          | **H1m refine**     | H1 micro-refinement; best WeedsGalore accuracy     |
| `..._i_h2refine_nomamba`        | **H2refine nomamba** | H/2 refinement, no Mamba; lowest Pi latency      |
| `..._j_h1micro_nomamba`         | **H1m nomamba**    | micro-refinement without the Mamba context mixer   |
| `..._k_h1micro_h32mamba`        | **H1m-H32 mamba**  | Mamba context placed at H/32                       |
| `..._l_h1micro_h16mamba`        | **H1m-H16 mamba**  | Mamba context at H/16; strongest weed recovery     |

**Baselines (thirteen).** In `models/baselines/`: BiSeNetV2, DDRNet-Slim, EGCM-UNet, Fast-SCNN,
a Frontiers attention-lite design, HCTNet, LightM-UNet, LMCSNet, Milioto/Bonnet, PIDNet-S,
PP-LiteSeg, ResLMFFNet, and STDC-Seg.

---

## Defended Results

This folder is our complete, defended output, kept separate from anything you generate so the
two never get confused:

- **`full_results/`** — the entire `results/` tree from our runs: per-model accuracy, latency,
  training logs, confusion matrices, and the leaderboards for both datasets.
- **`figures/`** — the figures from the thesis (per-class IoU, confusion matrices, training
  convergence, the accuracy–latency Pareto view, and the cross-dataset accuracy/FPS chart).
- **`metrics/`** — the consolidated inference CSVs that are the source of the reported numbers,
  plus the Raspberry Pi result notes.
- **`eda/`** — dataset statistics: class balance, split sizes, and the related tables/figures.
- **`raspberry_pi/`** — the Pi evaluation outputs and the edge-evaluation report.
- **`qualitative/`** — example predictions on both datasets.

> A note on folder naming: our defended PhenoBench runs were saved with a `_pheno_ft256` suffix,
> while the configs in this release write to a cleaner `_ft256` path. The numbers are the same;
> only the output folder name differs. When you retrain, your results use the config paths.

---

## Notes and limits

- All models are trained and evaluated at **256×256**.
- Each model is **one trained checkpoint** on fixed splits, so the small differences within the
  proposed family are a stable band rather than statistically separated values — we report
  descriptive evidence, not significance tests.
- The task is **three classes** (background, crop, weed); it does not separate weed species.
- The proposed family is reported as **five options, not one winner**. Which one to prefer
  depends on whether you care most about weed accuracy, overall accuracy, or the lowest edge
  latency.
