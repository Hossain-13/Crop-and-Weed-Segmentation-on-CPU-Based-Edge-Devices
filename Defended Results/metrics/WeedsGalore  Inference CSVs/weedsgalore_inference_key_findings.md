# WeedsGalore Inference Key Findings

Source CSVs:

- `weedsgalore_baselines_inference_summary.csv`
- `weedsgalore_proposed_inference_summary.csv`

Hardware labels in both files: GPU = GTX 1650 SUPER, CPU = AMD Ryzen 5 2600, Pi = Raspberry Pi 4B with 4 threads.

## Baseline Models

| Key finding | Model(s) | Main evidence | Interpretation |
|---|---|---:|---|
| Best baseline accuracy | LightM-UNet-Agri | mIoU 0.7850, FG mIoU 0.6896, Weed IoU 0.7083 | Highest baseline segmentation quality, but not deployable-speed on Pi. |
| Accuracy runner-up | LMCSNet-Agri | mIoU 0.7848, FG mIoU 0.6889, Weed IoU 0.7080 | Nearly tied with LightM-UNet, but slowest Pi result. |
| Best Pi speed | PP-LiteSeg-Agri | Pi 6.9961 FPS, 142.94 ms; mIoU 0.7156 | Fastest baseline on Pi, with a clear accuracy tradeoff. |
| Strong speed/accuracy baseline | DDRNet-Slim-Agri | mIoU 0.7355, Pi 6.7498 FPS, 148.15 ms | Best lightweight baseline balance among the fastest Pi models. |
| Mid-accuracy practical baseline | Frontiers Attention-Lite | mIoU 0.7567, Weed IoU 0.6828, Pi 4.1354 FPS | Better accuracy than the fastest models while still much faster than heavy baselines. |

## Proposed AMM-Net Variants

| Key finding | Variant | Main evidence | Interpretation |
|---|---|---:|---|
| Best proposed accuracy | AMM-Net-Exp1.5 (N) | mIoU 0.7852, FG mIoU 0.6891, Weed IoU 0.7177 | Best overall proposed score and best weed IoU in the proposed set. |
| Selected winner row | AMM-Net-H (H) | mIoU 0.7824, FG mIoU 0.6849, Weed IoU 0.7143, Pi 1.94 FPS | Marked as winner; close to top accuracy with available params and stable tradeoff. |
| Fastest proposed variant | AMM-Net-Base-NoMamba (A) | Pi 2.95 FPS, 339.03 ms; mIoU 0.7391 | Fastest AMM-Net variant, but accuracy drops sharply. |
| Best fast/high-accuracy compromise | AMM-Net-FastH2 (G) | mIoU 0.7773, Weed IoU 0.7055, Pi 2.39 FPS | Better deployment tradeoff than heavy high-accuracy variants if Pi speed is prioritized. |
| Mamba contribution check | H vs J NoMamba | H: mIoU 0.7824, Weed IoU 0.7143; J: mIoU 0.7779, Weed IoU 0.7082 | Mamba/refinement improves accuracy modestly, but the no-Mamba variant remains competitive. |

