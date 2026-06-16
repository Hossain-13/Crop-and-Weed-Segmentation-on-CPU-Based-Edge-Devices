# Device Shift Analysis: Local CPU vs Raspberry Pi Proxy

Last updated: 2026-05-21

This report explains how the model behavior changed when moving from the saved
local CPU benchmark results to the Raspberry Pi 5 proxy evaluation.

Important note:

```text
The Raspberry Pi results here are proxy results.
They were run on the local x86_64 lab machine with CPU-only inference,
batch size 1, CUDA disabled, and Raspberry Pi-style thread limits.
They are not real ARM Raspberry Pi hardware timings.
```

The purpose of this comparison is still useful: it shows what happens when the
deployment setting is changed from a high-performance local CPU benchmark to a
more constrained edge-style CPU profile.

![Device shift summary](figures/device_shift_summary.svg)

## What Changed Between The Two Runs

| Setting | Local saved CPU benchmark | Raspberry Pi 5 proxy |
|---|---:|---:|
| Hardware used | Lab workstation CPU | Same lab CPU, constrained |
| Device type | CPU | CPU |
| CUDA | No | No |
| Batch size | 1 | 1 |
| Threads | Prior saved best/sweep setting, often 8/16/32 | 4 |
| Input size | 608x608 | 608x608 |
| Checkpoint | Same model checkpoint | Same model checkpoint |
| Expected accuracy change | None or tiny floating-point noise | None or tiny floating-point noise |
| Expected latency change | Faster | Slower |

So the main thing to watch is:

```text
accuracy stays stable
latency gets worse when the CPU profile is constrained
```

## Best Model: Local vs Raspberry Pi Proxy

Model:

```text
kunet_resnet18_bottleneck_d1
```

### WeedsGalore 3-Class

| Metric | Local CPU | Raspberry Pi 5 proxy | Change |
|---|---:|---:|---:|
| Foreground mIoU | 0.7016 | 0.7016 | same |
| Weed IoU | 0.7239 | 0.7239 | same |
| Mean latency | 92.92 ms | 131.70 ms | 1.42x slower |
| FPS | 10.76 | 7.59 | lower |
| Params | 15.70M | 15.70M | same |
| Model size | 59.88 MB | 59.88 MB | same |

### PhenoBench 3-Class

| Metric | Local CPU | Raspberry Pi 5 proxy | Change |
|---|---:|---:|---:|
| Foreground mIoU | 0.7878 | 0.7878 | same |
| Weed IoU | 0.6467 | 0.6467 | same |
| Mean latency | 94.80 ms | 128.29 ms | 1.35x slower |
| FPS | 10.55 | 7.79 | lower |
| Params | 15.69M | 15.69M | same |
| Model size | 59.88 MB | 59.88 MB | same |

Interpretation:

```text
The model did not lose segmentation quality under the Raspberry Pi proxy.
The cost of the constrained edge profile was latency.
The best model moved from about 10.5 FPS locally to about 7.6-7.8 FPS
under the Pi 5 proxy.
```

## Raspberry Pi Proxy Ranking: WeedsGalore

| Rank | Model | Family | Foreground mIoU | Weed IoU | Mean ms | FPS | Edge score |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `kunet_resnet18_bottleneck_d1` | thesis CNN-Mamba | 0.7016 | 0.7239 | 131.70 | 7.59 | 0.908 |
| 2 | `unet_resnet34` | strong CPU reference | 0.5970 | 0.6228 | 146.80 | 6.81 | 0.779 |
| 3 | `unet_mobilenet_v2` | mobile CNN | 0.5405 | 0.6052 | 115.20 | 8.68 | 0.759 |
| 4 | `mambaout_tiny_fpn` | Mamba-style baseline | 0.5928 | 0.6244 | 264.54 | 3.78 | 0.681 |
| 5 | `mambaout_femto_fpn` | Mamba-style baseline | 0.3901 | 0.5056 | 92.53 | 10.81 | 0.632 |

Fast but weak examples:

| Model | Mean ms | FPS | Foreground mIoU | Weed IoU | What happened |
|---|---:|---:|---:|---:|---|
| `pidnet_s` | 18.95 | 52.76 | 0.0100 | 0.0000 | Very fast, but collapsed for this checkpoint/dataset. |
| `lraspp_mobilenetv3_large` | 32.21 | 31.04 | 0.0833 | 0.0949 | Fast, but too inaccurate for thesis target. |
| `deeplabv3_mobilenetv3_large` | 55.31 | 18.08 | 0.2473 | 0.2999 | Fast-ish, but far below KUNet on weed IoU. |

Takeaway:

```text
On WeedsGalore, the best edge-device model is not the fastest model.
KUNet wins because its weed/crop IoU advantage is large enough to justify
the extra latency.
```

## Raspberry Pi Proxy Ranking: PhenoBench

Only the models with available PhenoBench checkpoints were evaluated.

| Rank | Model | Family | Foreground mIoU | Weed IoU | Mean ms | FPS | Edge score |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `kunet_resnet18_bottleneck_d1` | thesis CNN-Mamba | 0.7878 | 0.6467 | 128.29 | 7.79 | 0.915 |
| 2 | `unet_mobilenet_v2` | mobile CNN | 0.5066 | 0.1279 | 117.52 | 8.51 | 0.484 |
| 3 | `unet_resnet34` | strong CPU reference | 0.5131 | 0.1054 | 137.36 | 7.28 | 0.456 |
| 4 | `mambaout_femto_fpn` | Mamba-style baseline | 0.4660 | 0.0662 | 94.11 | 10.63 | 0.450 |
| 5 | `mambaout_tiny_fpn` | Mamba-style baseline | 0.4930 | 0.0824 | 246.99 | 4.05 | 0.326 |
| 6 | `agri_mamba_lite_xs` | thesis lite Mamba | 0.0000 | 0.0000 | 40.60 | 24.63 | 0.200 |

Takeaway:

```text
On PhenoBench, KUNet is clearly the best deployment candidate.
It is not the fastest, but it is the only evaluated model with strong weed IoU.
The lightweight alternatives are faster but lose the rare weed class.
```

## Slowdown From Local CPU To Pi Proxy

The slowdown ratio compares previous local saved CPU latency to the Raspberry
Pi 5 proxy latency.

### WeedsGalore

| Model | Local ms | Pi proxy ms | Slowdown |
|---|---:|---:|---:|
| `kunet_resnet18_bottleneck_d1` | 92.92 | 131.70 | 1.42x |
| `unet_resnet34` | 91.94 | 146.80 | 1.60x |
| `unet_mobilenet_v2` | 80.54 | 115.20 | 1.43x |
| `mambaout_tiny_fpn` | 131.36 | 264.54 | 2.01x |
| `mambaout_femto_fpn` | 52.40 | 92.53 | 1.77x |

### PhenoBench

| Model | Local ms | Pi proxy ms | Slowdown |
|---|---:|---:|---:|
| `kunet_resnet18_bottleneck_d1` | 94.80 | 128.29 | 1.35x |
| `unet_mobilenet_v2` | 77.40 | 117.52 | 1.52x |
| `unet_resnet34` | 87.53 | 137.36 | 1.57x |
| `mambaout_femto_fpn` | 56.33 | 94.11 | 1.67x |
| `mambaout_tiny_fpn` | 125.63 | 246.99 | 1.97x |

Important nuance:

```text
The previous local numbers were not all measured with the same thread count.
Some were 8-thread runs, others 16- or 32-thread runs.
The Raspberry Pi proxy forces a 4-thread profile.
Therefore this table should be read as a practical deployment shift,
not as a pure hardware microbenchmark.
```

## What This Means For The Thesis

The Raspberry Pi proxy results support the central thesis direction:

```text
Use a CNN backbone for efficient local feature extraction.
Add Mamba only at the bottleneck to improve global context.
Keep the sequence length small enough for CPU inference.
```

The best model is slower than some edge baselines, but the faster models lose
too much segmentation quality, especially weed IoU. Since weed detection is the
main agronomic target, the KUNet bottleneck-Mamba model remains the strongest
edge deployment candidate.

## Deployment Conclusion

For Raspberry Pi 5 16GB-style deployment:

| Dataset | Best candidate | Why |
|---|---|---|
| WeedsGalore | `kunet_resnet18_bottleneck_d1` | Best edge score; strong weed IoU with acceptable Pi-proxy latency. |
| PhenoBench | `kunet_resnet18_bottleneck_d1` | Large weed IoU advantage over all available edge baselines. |

Expected Pi-proxy throughput for the best model:

```text
WeedsGalore:  131.70 ms/image, 7.59 FPS
PhenoBench:   128.29 ms/image, 7.79 FPS
```

For a real deployment claim, the next step is to copy `raspberry_eval/` to an
actual Raspberry Pi 5 16GB and rerun the same commands. The structure already
keeps manifests and reports separate, so the real Pi result can be added without
mixing it with the proxy result.

