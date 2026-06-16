# Reworked WeedsGalore Combined Leaderboard

Generated: 2026-06-05T19:31:08

## Summary

- Rows: 36
- Complete metric rows: 36
- 256x256 rows: 27
- 608x608 rows: 9
- Best mIoU: LightM-UNet-Agri 608x608 (0.8323 mIoU, 1.90 FPS)
- Fastest CPU FPS: DDRNet-Slim-Agri 256x256 (0.7355 mIoU, 294.28 FPS)
- Best 256x256 mIoU: Proposed Tradeoff Fusion H-H1MicroRefine (0.7852 mIoU, - FPS)
- Best 608x608 mIoU: LightM-UNet-Agri 608x608 (0.8323 mIoU, 1.90 FPS)

## 256x256 Leaderboard

| Rank | Group | Model | Variant | mIoU | FG mIoU | Crop IoU | Weed IoU | CPU FPS | CPU ms | Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | proposed | Proposed Tradeoff Fusion | H-H1MicroRefine | 0.7852 | 0.6891 | 0.6604 | 0.7177 | - | - | acc,no_lat,ckpt |
| 2 | baseline | LightM-UNet-Agri | 256x256 | 0.7850 | 0.6896 | 0.6708 | 0.7083 | 16.88 | 59.22 | acc,lat,no_ckpt |
| 3 | baseline | LMCSNet-Agri | 256x256 | 0.7848 | 0.6889 | 0.6699 | 0.7080 | 5.20 | 192.17 | acc,lat,no_ckpt |
| 4 | proposed | Proposed Tradeoff Fusion | E-H2H1Refine | 0.7828 | 0.6856 | 0.6567 | 0.7145 | 51.68 | 19.35 | acc,lat,no_ckpt |
| 5 | proposed | Proposed Tradeoff Fusion | H-H1MicroRefine | 0.7824 | 0.6849 | 0.6555 | 0.7143 | 81.54 | 12.26 | acc,lat,ckpt |
| 6 | proposed | Proposed Tradeoff Fusion | k_h1micro_h32mamba | 0.7815 | 0.6838 | 0.6591 | 0.7086 | - | - | acc,no_lat,ckpt |
| 7 | proposed | Proposed Tradeoff Fusion | l_h1micro_h16mamba | 0.7809 | 0.6829 | 0.6501 | 0.7157 | - | - | acc,no_lat,ckpt |
| 8 | proposed | Proposed Tradeoff Fusion | H-H1MicroRefine | 0.7799 | 0.6815 | 0.6508 | 0.7123 | - | - | acc,no_lat,ckpt |
| 9 | proposed | Proposed Tradeoff Fusion | j_h1micro_nomamba | 0.7779 | 0.6786 | 0.6491 | 0.7082 | - | - | acc,no_lat,ckpt |
| 10 | baseline | EGCM-UNet-Agri | 256x256 | 0.7779 | 0.6787 | 0.6492 | 0.7082 | 15.15 | 66.02 | acc,lat,no_ckpt |
| 11 | proposed | Proposed Tradeoff Fusion | G-DualFastH2Refine | 0.7773 | 0.6784 | 0.6513 | 0.7055 | 95.35 | 10.49 | acc,lat,no_ckpt |
| 12 | proposed | Proposed Tradeoff Fusion | I-H2RefineNoMamba | 0.7772 | 0.6787 | 0.6571 | 0.7002 | 92.48 | 10.81 | acc,lat,no_ckpt |
| 13 | proposed | Proposed Tradeoff Fusion | D-H2Refine | 0.7746 | 0.6743 | 0.6458 | 0.7027 | 90.07 | 11.10 | acc,lat,no_ckpt |
| 14 | baseline | Milioto-Bonnet-Agri | 256x256 | 0.7716 | 0.6698 | 0.6373 | 0.7024 | 58.13 | 17.20 | acc,lat,no_ckpt |
| 15 | proposed | Proposed Tradeoff Fusion | F-H2LiteRefine | 0.7697 | 0.6665 | 0.6305 | 0.7024 | 121.97 | 8.20 | acc,lat,no_ckpt |
| 16 | baseline | Frontiers Attention-Lite | 256x256 | 0.7567 | 0.6479 | 0.6130 | 0.6828 | 144.73 | 6.91 | acc,lat,no_ckpt |
| 17 | proposed | Proposed Tradeoff Fusion | C-H16H32Mamba | 0.7457 | 0.6339 | 0.6035 | 0.6644 | 123.94 | 8.07 | acc,lat,no_ckpt |
| 18 | baseline | HCTNet-Agri | 256x256 | 0.7434 | 0.6295 | 0.5934 | 0.6655 | 64.16 | 15.59 | acc,lat,no_ckpt |
| 19 | proposed | Proposed Tradeoff Fusion | B-H32Mamba | 0.7398 | 0.6254 | 0.5959 | 0.6548 | 136.44 | 7.33 | acc,lat,no_ckpt |
| 20 | proposed | Proposed Tradeoff Fusion | A-NoMamba | 0.7391 | 0.6243 | 0.5930 | 0.6555 | 139.63 | 7.16 | acc,lat,no_ckpt |
| 21 | baseline | STDC-Seg-Agri | 256x256 | 0.7389 | 0.6236 | 0.5917 | 0.6554 | 176.34 | 5.67 | acc,lat,no_ckpt |
| 22 | baseline | DDRNet-Slim-Agri | 256x256 | 0.7355 | 0.6189 | 0.5837 | 0.6541 | 294.28 | 3.40 | acc,lat,no_ckpt |
| 23 | baseline | PIDNet-S-Agri | 256x256 | 0.7340 | 0.6169 | 0.5858 | 0.6479 | 242.94 | 4.12 | acc,lat,no_ckpt |
| 24 | baseline | PP-LiteSeg-Agri | 256x256 | 0.7156 | 0.5899 | 0.5421 | 0.6376 | 207.79 | 4.81 | acc,lat,no_ckpt |
| 25 | baseline | ResLMFFNet-Agri | 256x256 | 0.7016 | 0.5704 | 0.5198 | 0.6211 | 77.40 | 12.92 | acc,lat,no_ckpt |
| 26 | baseline | BiSeNetV2-Agri | 256x256 | 0.6717 | 0.5301 | 0.4791 | 0.5812 | 229.02 | 4.37 | acc,lat,no_ckpt |
| 27 | baseline | Fast-SCNN-Agri | 256x256 | 0.6521 | 0.5021 | 0.4412 | 0.5630 | 241.85 | 4.13 | acc,lat,no_ckpt |

### 256x256 Details

| Rank | Model ID | Config | Result Folder | Best Checkpoint | Epochs | Best Val Score | CPU |
|---:|---|---|---|---|---:|---:|---|
| 1 | `proposed_tradeoff_fusion_n_h1micro_exp15_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_n_h1micro_exp15_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_n_h1micro_exp15_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_n_h1micro_exp15_ft256/proposed_tradeoff_fusion_n_h1micro_exp15_ft256/best.pth` | 146 | 0.6600 | - |
| 2 | `lightm_unet_agri_ft256` | `configs/experiments/baselines/lightm_unet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/lightm_unet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/lightm_unet_agri_ft256/lightm_unet_agri_ft256/best.pth` | 132 | 0.6671 | AMD Ryzen 9 9950X 16-Core Processor |
| 3 | `lmcsnet_agri_ft256` | `configs/experiments/baselines/lmcsnet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/lmcsnet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/lmcsnet_agri_ft256/lmcsnet_agri_ft256/best.pth` | 117 | 0.6786 | AMD Ryzen 9 9950X 16-Core Processor |
| 4 | `proposed_tradeoff_fusion_e_h2h1refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_e_h2h1refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_e_h2h1refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_e_h2h1refine_ft256/proposed_tradeoff_fusion_e_h2h1refine_ft256/best.pth` | 118 | 0.6599 | AMD Ryzen 9 9950X 16-Core Processor |
| 5 | `proposed_tradeoff_fusion_h_h1micro_refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_h_h1micro_refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_h_h1micro_refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_h_h1micro_refine_ft256/proposed_tradeoff_fusion_h_h1micro_refine_ft256/best.pth` | 123 | 0.6548 | AMD Ryzen 9 9950X 16-Core Processor |
| 6 | `proposed_tradeoff_fusion_k_h1micro_h32mamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_k_h1micro_h32mamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_k_h1micro_h32mamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_k_h1micro_h32mamba_ft256/proposed_tradeoff_fusion_k_h1micro_h32mamba_ft256/best.pth` | 150 | 0.6520 | - |
| 7 | `proposed_tradeoff_fusion_l_h1micro_h16mamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_l_h1micro_h16mamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_l_h1micro_h16mamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_l_h1micro_h16mamba_ft256/proposed_tradeoff_fusion_l_h1micro_h16mamba_ft256/best.pth` | 109 | 0.6627 | - |
| 8 | `proposed_tradeoff_fusion_m_h1micro_k11_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_m_h1micro_k11_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_m_h1micro_k11_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_m_h1micro_k11_ft256/proposed_tradeoff_fusion_m_h1micro_k11_ft256/best.pth` | 150 | 0.6533 | - |
| 9 | `proposed_tradeoff_fusion_j_h1micro_nomamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_j_h1micro_nomamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_j_h1micro_nomamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_j_h1micro_nomamba_ft256/proposed_tradeoff_fusion_j_h1micro_nomamba_ft256/best.pth` | 105 | 0.6467 | - |
| 10 | `egcm_unet_agri_ft256` | `configs/experiments/baselines/egcm_unet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/egcm_unet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/egcm_unet_agri_ft256/egcm_unet_agri_ft256/best.pth` | 119 | 0.6794 | AMD Ryzen 9 9950X 16-Core Processor |
| 11 | `proposed_tradeoff_fusion_g_dualfast_h2refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_g_dualfast_h2refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_g_dualfast_h2refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_g_dualfast_h2refine_ft256/proposed_tradeoff_fusion_g_dualfast_h2refine_ft256/best.pth` | 106 | 0.6509 | AMD Ryzen 9 9950X 16-Core Processor |
| 12 | `proposed_tradeoff_fusion_i_h2refine_nomamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_i_h2refine_nomamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_i_h2refine_nomamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_i_h2refine_nomamba_ft256/proposed_tradeoff_fusion_i_h2refine_nomamba_ft256/best.pth` | 126 | 0.6571 | AMD Ryzen 9 9950X 16-Core Processor |
| 13 | `proposed_tradeoff_fusion_d_h2refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_d_h2refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_d_h2refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_d_h2refine_ft256/proposed_tradeoff_fusion_d_h2refine_ft256/best.pth` | 135 | 0.6532 | AMD Ryzen 9 9950X 16-Core Processor |
| 14 | `milioto_bonnet_agri_ft256` | `configs/experiments/baselines/milioto_bonnet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/milioto_bonnet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/milioto_bonnet_agri_ft256/milioto_bonnet_agri_ft256/best.pth` | 127 | 0.6644 | AMD Ryzen 9 9950X 16-Core Processor |
| 15 | `proposed_tradeoff_fusion_f_h2lite_refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_f_h2lite_refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_f_h2lite_refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_f_h2lite_refine_ft256/proposed_tradeoff_fusion_f_h2lite_refine_ft256/best.pth` | 87 | 0.6449 | AMD Ryzen 9 9950X 16-Core Processor |
| 16 | `frontiers_attention_lite_ft256` | `configs/experiments/baselines/frontiers_attention_lite_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/frontiers_attention_lite_ft256` | `checkpoints/weedsgalore_3class/baselines/frontiers_attention_lite_ft256/frontiers_attention_lite_ft256/best.pth` | 134 | 0.6302 | AMD Ryzen 9 9950X 16-Core Processor |
| 17 | `proposed_tradeoff_fusion_c_h16h32mamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_c_h16h32mamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_c_h16h32mamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_c_h16h32mamba_ft256/proposed_tradeoff_fusion_c_h16h32mamba_ft256/best.pth` | 125 | 0.6018 | AMD Ryzen 9 9950X 16-Core Processor |
| 18 | `hctnet_agri_ft256` | `configs/experiments/baselines/hctnet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/hctnet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/hctnet_agri_ft256/hctnet_agri_ft256/best.pth` | 150 | 0.6079 | AMD Ryzen 9 9950X 16-Core Processor |
| 19 | `proposed_tradeoff_fusion_b_h32mamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_b_h32mamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_b_h32mamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_b_h32mamba_ft256/proposed_tradeoff_fusion_b_h32mamba_ft256/best.pth` | 150 | 0.5973 | AMD Ryzen 9 9950X 16-Core Processor |
| 20 | `proposed_tradeoff_fusion_a_nomamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_a_nomamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_a_nomamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_a_nomamba_ft256/proposed_tradeoff_fusion_a_nomamba_ft256/best.pth` | 115 | 0.6022 | AMD Ryzen 9 9950X 16-Core Processor |
| 21 | `stdc_seg_agri_ft256` | `configs/experiments/baselines/stdc_seg_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/stdc_seg_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/stdc_seg_agri_ft256/stdc_seg_agri_ft256/best.pth` | 113 | 0.6014 | AMD Ryzen 9 9950X 16-Core Processor |
| 22 | `ddrnet_slim_agri_ft256` | `configs/experiments/baselines/ddrnet_slim_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/ddrnet_slim_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/ddrnet_slim_agri_ft256/ddrnet_slim_agri_ft256/best.pth` | 117 | 0.5924 | AMD Ryzen 9 9950X 16-Core Processor |
| 23 | `pidnet_s_agri_ft256` | `configs/experiments/baselines/pidnet_s_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/pidnet_s_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/pidnet_s_agri_ft256/pidnet_s_agri_ft256/best.pth` | 147 | 0.5927 | AMD Ryzen 9 9950X 16-Core Processor |
| 24 | `pp_liteseg_agri_ft256` | `configs/experiments/baselines/pp_liteseg_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/pp_liteseg_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/pp_liteseg_agri_ft256/pp_liteseg_agri_ft256/best.pth` | 115 | 0.5604 | AMD Ryzen 9 9950X 16-Core Processor |
| 25 | `reslmffnet_agri_ft256` | `configs/experiments/baselines/reslmffnet_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/reslmffnet_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/reslmffnet_agri_ft256/reslmffnet_agri_ft256/best.pth` | 150 | 0.5468 | AMD Ryzen 9 9950X 16-Core Processor |
| 26 | `bisenetv2_agri_ft256` | `configs/experiments/baselines/bisenetv2_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/bisenetv2_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/bisenetv2_agri_ft256/bisenetv2_agri_ft256/best.pth` | 144 | 0.5074 | AMD Ryzen 9 9950X 16-Core Processor |
| 27 | `fast_scnn_agri_ft256` | `configs/experiments/baselines/fast_scnn_agri_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/baselines/fast_scnn_agri_ft256` | `checkpoints/weedsgalore_3class/baselines/fast_scnn_agri_ft256/fast_scnn_agri_ft256/best.pth` | 114 | 0.4674 | AMD Ryzen 9 9950X 16-Core Processor |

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

