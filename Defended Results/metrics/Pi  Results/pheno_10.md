# PhenoBench Pi Proposed Leaderboard — First 10 Models

| Rank | Model | Variant | mIoU | FG mIoU | Crop IoU | Weed IoU | CPU FPS | CPU ms | P95 ms | Status |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | AMM-Net-H16 | l_h1micro_h16mamba | 0.8078 | 0.7185 | 0.8978 | 0.5393 | 1.98 | 503.95 | 565.14 | acc,lat,ckpt |
| 2 | AMM-Net-H32 | k_h1micro_h32mamba | 0.8064 | 0.7165 | 0.8966 | 0.5364 | 2.00 | 500.36 | 564.90 | acc,lat,ckpt |
| 3 | AMM-Net-NoMamba | j_h1micro_nomamba | 0.8059 | 0.7158 | 0.8970 | 0.5346 | 1.98 | 503.93 | 568.12 | acc,lat,ckpt |
| 4 | AMM-Net-K11 | m_h1micro_k11 | 0.8049 | 0.7143 | 0.8957 | 0.5330 | 1.95 | 512.36 | 579.29 | acc,lat,ckpt |
| 5 | AMM-Net-H | h_h1micro_refine | 0.8046 | 0.7137 | 0.8979 | 0.5296 | 1.95 | 511.87 | 564.98 | acc,lat,ckpt |
| 6 | AMM-Net-H2 | d_h2refine | 0.8034 | 0.7121 | 0.8970 | 0.5272 | 2.19 | 457.59 | 511.17 | acc,lat,ckpt |
| 7 | AMM-Net-Exp1.5 | n_h1micro_exp15 | 0.8032 | 0.7118 | 0.8957 | 0.5279 | 1.95 | 512.51 | 565.81 | acc,lat,ckpt |
| 8 | AMM-Net-H2-NoMamba | i_h2refine_nomamba | 0.8030 | 0.7116 | 0.8967 | 0.5266 | 2.24 | 446.56 | 495.75 | acc,lat,ckpt |
| 9 | AMM-Net-FastH2 | g_dualfast_h2refine | 0.7984 | 0.7051 | 0.8910 | 0.5191 | 2.41 | 415.35 | 479.42 | acc,lat,ckpt |
| 10 | AMM-Net-LiteH2 | f_h2lite_refine | 0.7977 | 0.7041 | 0.8885 | 0.5198 | 2.61 | 382.44 | 446.24 | acc,lat,ckpt |



# WeedsGalore Pi Proposed Leaderboard — AMM-Net A–N

| Rank | Model | Variant | mIoU | FG mIoU | Crop IoU | Weed IoU | CPU FPS | CPU ms | P95 ms | Status |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | AMM-Net-Exp1.5 | n_h1micro_exp15 | 0.7853 | 0.6893 | 0.6607 | 0.7178 | 1.94 | 514.70 | 579.11 | acc,lat,ckpt |
| 2 | AMM-Net-H | h_h1micro_refine | 0.7836 | 0.6872 | 0.6614 | 0.7129 | 1.94 | 514.49 | 584.85 | acc,lat,ckpt |
| 3 | AMM-Net-H2H1 | e_h2h1refine | 0.7828 | 0.6855 | 0.6566 | 0.7144 | 1.43 | 697.04 | 795.42 | acc,lat,ckpt |
| 4 | AMM-Net-H32 | k_h1micro_h32mamba | 0.7816 | 0.6840 | 0.6593 | 0.7086 | 1.98 | 506.09 | 583.44 | acc,lat,ckpt |
| 5 | AMM-Net-H16 | l_h1micro_h16mamba | 0.7807 | 0.6826 | 0.6497 | 0.7155 | 1.97 | 508.22 | 565.34 | acc,lat,ckpt |
| 6 | AMM-Net-K11 | m_h1micro_k11 | 0.7796 | 0.6812 | 0.6503 | 0.7121 | 1.95 | 511.52 | 580.91 | acc,lat,ckpt |
| 7 | AMM-Net-NoMamba | j_h1micro_nomamba | 0.7780 | 0.6787 | 0.6492 | 0.7082 | 1.93 | 518.83 | 579.41 | acc,lat,ckpt |
| 8 | AMM-Net-H2-NoMamba | i_h2refine_nomamba | 0.7775 | 0.6791 | 0.6579 | 0.7003 | 2.25 | 445.08 | 517.29 | acc,lat,ckpt |
| 9 | AMM-Net-FastH2 | g_dualfast_h2refine | 0.7773 | 0.6783 | 0.6512 | 0.7054 | 2.39 | 417.61 | 481.37 | acc,lat,ckpt |
| 10 | AMM-Net-H2 | d_h2refine | 0.7743 | 0.6739 | 0.6452 | 0.7025 | 2.11 | 473.60 | 537.37 | acc,lat,ckpt |
| 11 | AMM-Net-LiteH2 | f_h2lite_refine | 0.7699 | 0.6667 | 0.6312 | 0.7023 | 2.60 | 384.39 | 456.98 | acc,lat,ckpt |
| 12 | AMM-Net-H16H32 | c_h16h32mamba | 0.7459 | 0.6342 | 0.6041 | 0.6643 | 2.89 | 346.41 | 407.88 | acc,lat,ckpt |
| 13 | AMM-Net-H32-Base | b_h32mamba | 0.7397 | 0.6252 | 0.5960 | 0.6545 | 2.92 | 342.19 | 403.23 | acc,lat,ckpt |
| 14 | AMM-Net-Base-NoMamba | a_nomamba | 0.7389 | 0.6239 | 0.5926 | 0.6553 | 2.95 | 339.03 | 396.51 | acc,lat,ckpt |

## Run-order view

| Order | Model | Variant | mIoU | CPU FPS | CPU ms | Status |
|---:|---|---|---:|---:|---:|---|
| 1 | AMM-Net-H | h_h1micro_refine | 0.7836 | 1.94 | 514.49 | acc,lat,ckpt |
| 2 | AMM-Net-NoMamba | j_h1micro_nomamba | 0.7780 | 1.93 | 518.83 | acc,lat,ckpt |
| 3 | AMM-Net-H32 | k_h1micro_h32mamba | 0.7816 | 1.98 | 506.09 | acc,lat,ckpt |
| 4 | AMM-Net-H16 | l_h1micro_h16mamba | 0.7807 | 1.97 | 508.22 | acc,lat,ckpt |
| 5 | AMM-Net-K11 | m_h1micro_k11 | 0.7796 | 1.95 | 511.52 | acc,lat,ckpt |
| 6 | AMM-Net-Exp1.5 | n_h1micro_exp15 | 0.7853 | 1.94 | 514.70 | acc,lat,ckpt |
| 7 | AMM-Net-FastH2 | g_dualfast_h2refine | 0.7773 | 2.39 | 417.61 | acc,lat,ckpt |
| 8 | AMM-Net-H2-NoMamba | i_h2refine_nomamba | 0.7775 | 2.25 | 445.08 | acc,lat,ckpt |
| 9 | AMM-Net-LiteH2 | f_h2lite_refine | 0.7699 | 2.60 | 384.39 | acc,lat,ckpt |
| 10 | AMM-Net-H2 | d_h2refine | 0.7743 | 2.11 | 473.60 | acc,lat,ckpt |
| 11 | AMM-Net-H2H1 | e_h2h1refine | 0.7828 | 1.43 | 697.04 | acc,lat,ckpt |
| 12 | AMM-Net-H16H32 | c_h16h32mamba | 0.7459 | 2.89 | 346.41 | acc,lat,ckpt |
| 13 | AMM-Net-H32-Base | b_h32mamba | 0.7397 | 2.92 | 342.19 | acc,lat,ckpt |
| 14 | AMM-Net-Base-NoMamba | a_nomamba | 0.7389 | 2.95 | 339.03 | acc,lat,ckpt |