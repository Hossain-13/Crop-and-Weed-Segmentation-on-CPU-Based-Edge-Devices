# Reworked WeedsGalore Proposed Model Leaderboard

Generated: 2026-06-05T19:31:08

## Summary

- Rows: 14
- Complete metric rows: 14
- 256x256 rows: 14
- 608x608 rows: 0
- Best mIoU: Proposed Tradeoff Fusion H-H1MicroRefine (0.7852 mIoU, - FPS)
- Fastest CPU FPS: Proposed Tradeoff Fusion A-NoMamba (0.7391 mIoU, 139.63 FPS)
- Best 256x256 mIoU: Proposed Tradeoff Fusion H-H1MicroRefine (0.7852 mIoU, - FPS)

## 256x256 Leaderboard

| Rank | Group | Model | Variant | mIoU | FG mIoU | Crop IoU | Weed IoU | CPU FPS | CPU ms | Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | proposed | Proposed Tradeoff Fusion | H-H1MicroRefine | 0.7852 | 0.6891 | 0.6604 | 0.7177 | - | - | acc,no_lat,ckpt |
| 2 | proposed | Proposed Tradeoff Fusion | E-H2H1Refine | 0.7828 | 0.6856 | 0.6567 | 0.7145 | 51.68 | 19.35 | acc,lat,no_ckpt |
| 3 | proposed | Proposed Tradeoff Fusion | H-H1MicroRefine | 0.7824 | 0.6849 | 0.6555 | 0.7143 | 81.54 | 12.26 | acc,lat,ckpt |
| 4 | proposed | Proposed Tradeoff Fusion | k_h1micro_h32mamba | 0.7815 | 0.6838 | 0.6591 | 0.7086 | - | - | acc,no_lat,ckpt |
| 5 | proposed | Proposed Tradeoff Fusion | l_h1micro_h16mamba | 0.7809 | 0.6829 | 0.6501 | 0.7157 | - | - | acc,no_lat,ckpt |
| 6 | proposed | Proposed Tradeoff Fusion | H-H1MicroRefine | 0.7799 | 0.6815 | 0.6508 | 0.7123 | - | - | acc,no_lat,ckpt |
| 7 | proposed | Proposed Tradeoff Fusion | j_h1micro_nomamba | 0.7779 | 0.6786 | 0.6491 | 0.7082 | - | - | acc,no_lat,ckpt |
| 8 | proposed | Proposed Tradeoff Fusion | G-DualFastH2Refine | 0.7773 | 0.6784 | 0.6513 | 0.7055 | 95.35 | 10.49 | acc,lat,no_ckpt |
| 9 | proposed | Proposed Tradeoff Fusion | I-H2RefineNoMamba | 0.7772 | 0.6787 | 0.6571 | 0.7002 | 92.48 | 10.81 | acc,lat,no_ckpt |
| 10 | proposed | Proposed Tradeoff Fusion | D-H2Refine | 0.7746 | 0.6743 | 0.6458 | 0.7027 | 90.07 | 11.10 | acc,lat,no_ckpt |
| 11 | proposed | Proposed Tradeoff Fusion | F-H2LiteRefine | 0.7697 | 0.6665 | 0.6305 | 0.7024 | 121.97 | 8.20 | acc,lat,no_ckpt |
| 12 | proposed | Proposed Tradeoff Fusion | C-H16H32Mamba | 0.7457 | 0.6339 | 0.6035 | 0.6644 | 123.94 | 8.07 | acc,lat,no_ckpt |
| 13 | proposed | Proposed Tradeoff Fusion | B-H32Mamba | 0.7398 | 0.6254 | 0.5959 | 0.6548 | 136.44 | 7.33 | acc,lat,no_ckpt |
| 14 | proposed | Proposed Tradeoff Fusion | A-NoMamba | 0.7391 | 0.6243 | 0.5930 | 0.6555 | 139.63 | 7.16 | acc,lat,no_ckpt |

### 256x256 Details

| Rank | Model ID | Config | Result Folder | Best Checkpoint | Epochs | Best Val Score | CPU |
|---:|---|---|---|---|---:|---:|---|
| 1 | `proposed_tradeoff_fusion_n_h1micro_exp15_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_n_h1micro_exp15_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_n_h1micro_exp15_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_n_h1micro_exp15_ft256/proposed_tradeoff_fusion_n_h1micro_exp15_ft256/best.pth` | 146 | 0.6600 | - |
| 2 | `proposed_tradeoff_fusion_e_h2h1refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_e_h2h1refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_e_h2h1refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_e_h2h1refine_ft256/proposed_tradeoff_fusion_e_h2h1refine_ft256/best.pth` | 118 | 0.6599 | AMD Ryzen 9 9950X 16-Core Processor |
| 3 | `proposed_tradeoff_fusion_h_h1micro_refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_h_h1micro_refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_h_h1micro_refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_h_h1micro_refine_ft256/proposed_tradeoff_fusion_h_h1micro_refine_ft256/best.pth` | 123 | 0.6548 | AMD Ryzen 9 9950X 16-Core Processor |
| 4 | `proposed_tradeoff_fusion_k_h1micro_h32mamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_k_h1micro_h32mamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_k_h1micro_h32mamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_k_h1micro_h32mamba_ft256/proposed_tradeoff_fusion_k_h1micro_h32mamba_ft256/best.pth` | 150 | 0.6520 | - |
| 5 | `proposed_tradeoff_fusion_l_h1micro_h16mamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_l_h1micro_h16mamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_l_h1micro_h16mamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_l_h1micro_h16mamba_ft256/proposed_tradeoff_fusion_l_h1micro_h16mamba_ft256/best.pth` | 109 | 0.6627 | - |
| 6 | `proposed_tradeoff_fusion_m_h1micro_k11_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_m_h1micro_k11_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_m_h1micro_k11_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_m_h1micro_k11_ft256/proposed_tradeoff_fusion_m_h1micro_k11_ft256/best.pth` | 150 | 0.6533 | - |
| 7 | `proposed_tradeoff_fusion_j_h1micro_nomamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_j_h1micro_nomamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_j_h1micro_nomamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_j_h1micro_nomamba_ft256/proposed_tradeoff_fusion_j_h1micro_nomamba_ft256/best.pth` | 105 | 0.6467 | - |
| 8 | `proposed_tradeoff_fusion_g_dualfast_h2refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_g_dualfast_h2refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_g_dualfast_h2refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_g_dualfast_h2refine_ft256/proposed_tradeoff_fusion_g_dualfast_h2refine_ft256/best.pth` | 106 | 0.6509 | AMD Ryzen 9 9950X 16-Core Processor |
| 9 | `proposed_tradeoff_fusion_i_h2refine_nomamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_i_h2refine_nomamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_i_h2refine_nomamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_i_h2refine_nomamba_ft256/proposed_tradeoff_fusion_i_h2refine_nomamba_ft256/best.pth` | 126 | 0.6571 | AMD Ryzen 9 9950X 16-Core Processor |
| 10 | `proposed_tradeoff_fusion_d_h2refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_d_h2refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_d_h2refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_d_h2refine_ft256/proposed_tradeoff_fusion_d_h2refine_ft256/best.pth` | 135 | 0.6532 | AMD Ryzen 9 9950X 16-Core Processor |
| 11 | `proposed_tradeoff_fusion_f_h2lite_refine_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_f_h2lite_refine_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_f_h2lite_refine_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_f_h2lite_refine_ft256/proposed_tradeoff_fusion_f_h2lite_refine_ft256/best.pth` | 87 | 0.6449 | AMD Ryzen 9 9950X 16-Core Processor |
| 12 | `proposed_tradeoff_fusion_c_h16h32mamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_c_h16h32mamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_c_h16h32mamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_c_h16h32mamba_ft256/proposed_tradeoff_fusion_c_h16h32mamba_ft256/best.pth` | 125 | 0.6018 | AMD Ryzen 9 9950X 16-Core Processor |
| 13 | `proposed_tradeoff_fusion_b_h32mamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_b_h32mamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_b_h32mamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_b_h32mamba_ft256/proposed_tradeoff_fusion_b_h32mamba_ft256/best.pth` | 150 | 0.5973 | AMD Ryzen 9 9950X 16-Core Processor |
| 14 | `proposed_tradeoff_fusion_a_nomamba_ft256` | `configs/experiments/proposed/proposed_tradeoff_fusion_a_nomamba_weedsgalore_3class_ft256.yaml` | `results/weedsgalore_3class/proposed/proposed_tradeoff_fusion_a_nomamba_ft256` | `checkpoints/weedsgalore_3class/proposed/proposed_tradeoff_fusion_a_nomamba_ft256/proposed_tradeoff_fusion_a_nomamba_ft256/best.pth` | 115 | 0.6022 | AMD Ryzen 9 9950X 16-Core Processor |

## 608x608 Leaderboard

No 608x608 rows found yet.

### 608x608 Details

No 608x608 details yet.

