# Reworked WeedsGalore Baseline Leaderboard

Generated: 2026-06-05T19:31:08

## Summary

- Rows: 22
- Complete metric rows: 22
- 256x256 rows: 13
- 608x608 rows: 9
- Best mIoU: LightM-UNet-Agri 608x608 (0.8323 mIoU, 1.90 FPS)
- Fastest CPU FPS: DDRNet-Slim-Agri 256x256 (0.7355 mIoU, 294.28 FPS)
- Best 256x256 mIoU: LightM-UNet-Agri 256x256 (0.7850 mIoU, 16.88 FPS)
- Best 608x608 mIoU: LightM-UNet-Agri 608x608 (0.8323 mIoU, 1.90 FPS)

## 256x256 Leaderboard

| Rank | Group | Model | Variant | mIoU | FG mIoU | Crop IoU | Weed IoU | CPU FPS | CPU ms | Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | baseline | LightM-UNet-Agri | 256x256 | 0.7850 | 0.6896 | 0.6708 | 0.7083 | 16.88 | 59.22 | acc,lat,no_ckpt |
| 2 | baseline | LMCSNet-Agri | 256x256 | 0.7848 | 0.6889 | 0.6699 | 0.7080 | 5.20 | 192.17 | acc,lat,no_ckpt |
| 3 | baseline | EGCM-UNet-Agri | 256x256 | 0.7779 | 0.6787 | 0.6492 | 0.7082 | 15.15 | 66.02 | acc,lat,no_ckpt |
| 4 | baseline | Milioto-Bonnet-Agri | 256x256 | 0.7716 | 0.6698 | 0.6373 | 0.7024 | 58.13 | 17.20 | acc,lat,no_ckpt |
| 5 | baseline | Frontiers Attention-Lite | 256x256 | 0.7567 | 0.6479 | 0.6130 | 0.6828 | 144.73 | 6.91 | acc,lat,no_ckpt |
| 6 | baseline | HCTNet-Agri | 256x256 | 0.7434 | 0.6295 | 0.5934 | 0.6655 | 64.16 | 15.59 | acc,lat,no_ckpt |
| 7 | baseline | STDC-Seg-Agri | 256x256 | 0.7389 | 0.6236 | 0.5917 | 0.6554 | 176.34 | 5.67 | acc,lat,no_ckpt |
| 8 | baseline | DDRNet-Slim-Agri | 256x256 | 0.7355 | 0.6189 | 0.5837 | 0.6541 | 294.28 | 3.40 | acc,lat,no_ckpt |
| 9 | baseline | PIDNet-S-Agri | 256x256 | 0.7340 | 0.6169 | 0.5858 | 0.6479 | 242.94 | 4.12 | acc,lat,no_ckpt |
| 10 | baseline | PP-LiteSeg-Agri | 256x256 | 0.7156 | 0.5899 | 0.5421 | 0.6376 | 207.79 | 4.81 | acc,lat,no_ckpt |
| 11 | baseline | ResLMFFNet-Agri | 256x256 | 0.7016 | 0.5704 | 0.5198 | 0.6211 | 77.40 | 12.92 | acc,lat,no_ckpt |
| 12 | baseline | BiSeNetV2-Agri | 256x256 | 0.6717 | 0.5301 | 0.4791 | 0.5812 | 229.02 | 4.37 | acc,lat,no_ckpt |
| 13 | baseline | Fast-SCNN-Agri | 256x256 | 0.6521 | 0.5021 | 0.4412 | 0.5630 | 241.85 | 4.13 | acc,lat,no_ckpt |

### 256x256 Details

| Rank | Model ID | Config | Result Folder | Best Checkpoint | Epochs | Best Val Score | CPU |
|---:|---|---|---|---|---:|---:|---|
| 1 | `lightm_unet_agri_ft256` | `configs/experiments/baselines/lightm_unet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/lightm_unet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/lightm_unet_agri_ft256/lightm_unet_agri_ft256/best.pth` | 132 | 0.6671 | AMD Ryzen 9 9950X 16-Core Processor |
| 2 | `lmcsnet_agri_ft256` | `configs/experiments/baselines/lmcsnet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/lmcsnet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/lmcsnet_agri_ft256/lmcsnet_agri_ft256/best.pth` | 117 | 0.6786 | AMD Ryzen 9 9950X 16-Core Processor |
| 3 | `egcm_unet_agri_ft256` | `configs/experiments/baselines/egcm_unet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/egcm_unet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/egcm_unet_agri_ft256/egcm_unet_agri_ft256/best.pth` | 119 | 0.6794 | AMD Ryzen 9 9950X 16-Core Processor |
| 4 | `milioto_bonnet_agri_ft256` | `configs/experiments/baselines/milioto_bonnet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/milioto_bonnet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/milioto_bonnet_agri_ft256/milioto_bonnet_agri_ft256/best.pth` | 127 | 0.6644 | AMD Ryzen 9 9950X 16-Core Processor |
| 5 | `frontiers_attention_lite_ft256` | `configs/experiments/baselines/frontiers_attention_lite_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/frontiers_attention_lite_ft256` | `checkpoints/weedsgalore_3class/baselines/frontiers_attention_lite_ft256/frontiers_attention_lite_ft256/best.pth` | 134 | 0.6302 | AMD Ryzen 9 9950X 16-Core Processor |
| 6 | `hctnet_agri_ft256` | `configs/experiments/baselines/hctnet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/hctnet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/hctnet_agri_ft256/hctnet_agri_ft256/best.pth` | 150 | 0.6079 | AMD Ryzen 9 9950X 16-Core Processor |
| 7 | `stdc_seg_agri_ft256` | `configs/experiments/baselines/stdc_seg_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/stdc_seg_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/stdc_seg_agri_ft256/stdc_seg_agri_ft256/best.pth` | 113 | 0.6014 | AMD Ryzen 9 9950X 16-Core Processor |
| 8 | `ddrnet_slim_agri_ft256` | `configs/experiments/baselines/ddrnet_slim_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/ddrnet_slim_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/ddrnet_slim_agri_ft256/ddrnet_slim_agri_ft256/best.pth` | 117 | 0.5924 | AMD Ryzen 9 9950X 16-Core Processor |
| 9 | `pidnet_s_agri_ft256` | `configs/experiments/baselines/pidnet_s_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/pidnet_s_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/pidnet_s_agri_ft256/pidnet_s_agri_ft256/best.pth` | 147 | 0.5927 | AMD Ryzen 9 9950X 16-Core Processor |
| 10 | `pp_liteseg_agri_ft256` | `configs/experiments/baselines/pp_liteseg_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/pp_liteseg_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/pp_liteseg_agri_ft256/pp_liteseg_agri_ft256/best.pth` | 115 | 0.5604 | AMD Ryzen 9 9950X 16-Core Processor |
| 11 | `reslmffnet_agri_ft256` | `configs/experiments/baselines/reslmffnet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/reslmffnet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/reslmffnet_agri_ft256/reslmffnet_agri_ft256/best.pth` | 150 | 0.5468 | AMD Ryzen 9 9950X 16-Core Processor |
| 12 | `bisenetv2_agri_ft256` | `configs/experiments/baselines/bisenetv2_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/bisenetv2_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/bisenetv2_agri_ft256/bisenetv2_agri_ft256/best.pth` | 144 | 0.5074 | AMD Ryzen 9 9950X 16-Core Processor |
| 13 | `fast_scnn_agri_ft256` | `configs/experiments/baselines/fast_scnn_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/fast_scnn_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/fast_scnn_agri_ft256/fast_scnn_agri_ft256/best.pth` | 114 | 0.4674 | AMD Ryzen 9 9950X 16-Core Processor |

## 608x608 Leaderboard

| Rank | Group | Model | Variant | mIoU | FG mIoU | Crop IoU | Weed IoU | CPU FPS | CPU ms | Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | baseline | LightM-UNet-Agri | 608x608 | 0.8323 | 0.7568 | 0.7413 | 0.7723 | 1.90 | 527.55 | acc,lat,no_ckpt |
| 2 | baseline | EGCM-UNet-Agri | 608x608 | 0.8278 | 0.7498 | 0.7248 | 0.7749 | 1.24 | 804.06 | acc,lat,no_ckpt |
| 3 | baseline | LMCSNet-Agri | 608x608 | 0.8273 | 0.7491 | 0.7259 | 0.7724 | 0.18 | 5465.78 | acc,lat,no_ckpt |
| 4 | baseline | Milioto-Bonnet-Agri | 608x608 | 0.8226 | 0.7428 | 0.7181 | 0.7675 | 4.32 | 231.39 | acc,lat,no_ckpt |
| 5 | baseline | HCTNet-Agri | 608x608 | 0.8154 | 0.7320 | 0.7082 | 0.7558 | 8.85 | 112.98 | acc,lat,no_ckpt |
| 6 | baseline | Frontiers Attention-Lite | 608x608 | 0.8135 | 0.7286 | 0.6983 | 0.7590 | 26.63 | 37.55 | acc,lat,no_ckpt |
| 7 | baseline | ResLMFFNet-Agri | 608x608 | 0.8102 | 0.7259 | 0.7137 | 0.7380 | 21.99 | 45.48 | acc,lat,no_ckpt |
| 8 | baseline | Fast-SCNN-Agri | 608x608 | 0.7570 | 0.6492 | 0.6246 | 0.6739 | 69.19 | 14.45 | acc,lat,no_ckpt |
| 9 | baseline | PIDNet-S-Agri | 608x608 | 0.7453 | 0.6303 | 0.5938 | 0.6669 | 72.96 | 13.71 | acc,lat,no_ckpt |

### 608x608 Details

| Rank | Model ID | Config | Result Folder | Best Checkpoint | Epochs | Best Val Score | CPU |
|---:|---|---|---|---|---:|---:|---|
| 1 | `lightm_unet_agri_608` | `configs/experiments/baselines/lightm_unet_agri_weedsgalore_3class_608.yaml` | `results/weedsgalore_3class/baselines/lightm_unet_agri_608` | `checkpoints/weedsgalore_3class/baselines/lightm_unet_agri_608/lightm_unet_agri_608/best.pth` | 112 | 0.7382 | AMD Ryzen 9 9950X 16-Core Processor |
| 2 | `egcm_unet_agri_608` | `configs/experiments/baselines/egcm_unet_agri_weedsgalore_3class_608.yaml` | `results/weedsgalore_3class/baselines/egcm_unet_agri_608` | `checkpoints/weedsgalore_3class/baselines/egcm_unet_agri_608/egcm_unet_agri_608/best.pth` | 84 | 0.7464 | AMD Ryzen 9 9950X 16-Core Processor |
| 3 | `lmcsnet_agri_608` | `configs/experiments/baselines/lmcsnet_agri_weedsgalore_3class_608.yaml` | `results/weedsgalore_3class/baselines/lmcsnet_agri_608` | `checkpoints/weedsgalore_3class/baselines/lmcsnet_agri_608/lmcsnet_agri_608/best.pth` | 149 | 0.7372 | AMD Ryzen 9 9950X 16-Core Processor |
| 4 | `milioto_bonnet_agri_608` | `configs/experiments/baselines/milioto_bonnet_agri_weedsgalore_3class_608.yaml` | `results/weedsgalore_3class/baselines/milioto_bonnet_agri_608` | `checkpoints/weedsgalore_3class/baselines/milioto_bonnet_agri_608/milioto_bonnet_agri_608/best.pth` | 129 | 0.7440 | AMD Ryzen 9 9950X 16-Core Processor |
| 5 | `hctnet_agri_608` | `configs/experiments/baselines/hctnet_agri_weedsgalore_3class_608.yaml` | `results/weedsgalore_3class/baselines/hctnet_agri_608` | `checkpoints/weedsgalore_3class/baselines/hctnet_agri_608/hctnet_agri_608/best.pth` | 112 | 0.7192 | AMD Ryzen 9 9950X 16-Core Processor |
| 6 | `frontiers_attention_lite_608` | `configs/experiments/baselines/frontiers_attention_lite_weedsgalore_3class_608.yaml` | `results/weedsgalore_3class/baselines/frontiers_attention_lite_608` | `checkpoints/weedsgalore_3class/baselines/frontiers_attention_lite_608/frontiers_attention_lite_608/best.pth` | 133 | 0.7251 | AMD Ryzen 9 9950X 16-Core Processor |
| 7 | `reslmffnet_agri_608` | `configs/experiments/baselines/reslmffnet_agri_weedsgalore_3class_608.yaml` | `results/weedsgalore_3class/baselines/reslmffnet_agri_608` | `checkpoints/weedsgalore_3class/baselines/reslmffnet_agri_608/reslmffnet_agri_608/best.pth` | 150 | 0.7058 | AMD Ryzen 9 9950X 16-Core Processor |
| 8 | `fast_scnn_agri_608` | `configs/experiments/baselines/fast_scnn_agri_weedsgalore_3class_608.yaml` | `results/weedsgalore_3class/baselines/fast_scnn_agri_608` | `checkpoints/weedsgalore_3class/baselines/fast_scnn_agri_608/fast_scnn_agri_608/best.pth` | 106 | 0.6078 | AMD Ryzen 9 9950X 16-Core Processor |
| 9 | `pidnet_s_agri_608` | `configs/experiments/baselines/pidnet_s_agri_weedsgalore_3class_608.yaml` | `results/weedsgalore_3class/baselines/pidnet_s_agri_608` | `checkpoints/weedsgalore_3class/baselines/pidnet_s_agri_608/pidnet_s_agri_608/best.pth` | 49 | 0.6006 | AMD Ryzen 9 9950X 16-Core Processor |

