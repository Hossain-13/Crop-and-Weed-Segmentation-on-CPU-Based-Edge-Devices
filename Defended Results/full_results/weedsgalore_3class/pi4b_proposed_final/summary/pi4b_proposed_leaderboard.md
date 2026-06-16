# Pi4B Proposed Model Leaderboard

Generated: 2026-06-05T10:20:50
Eval result folder: `results/weedsgalore_3class/pi4b_proposed_final`
Host machine: `aarch64`
Required latency threads: `4`

This leaderboard is built only from the isolated Pi eval folder above. It still reads each CSV from bottom to top and takes the latest matching CPU/shape/thread row, so repeated runs in the same folder will use the newest valid row.

| Rank | Variant | mIoU | FG mIoU | Crop IoU | Weed IoU | FPS | Mean ms | P95 ms | Threads | Status | CPU | CSV rows |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | E-H2H1Refine | 0.7828 | 0.6855 | 0.6566 | 0.7144 | 1.35 | 740.53 | 1204.16 | 4 | acc,lat,ckpt | Unknown CPU | acc:7 lat:7 |
| 2 | H-H1MicroRefine | 0.7822 | 0.6847 | 0.6551 | 0.7143 | 1.94 | 514.27 | 573.47 | 4 | acc,lat,ckpt | Unknown CPU | acc:2 lat:2 |
| 3 | I-H2RefineNoMamba | 0.7775 | 0.6791 | 0.6579 | 0.7003 | 2.25 | 444.78 | 488.62 | 4 | acc,lat,ckpt | Unknown CPU | acc:4 lat:4 |
| 4 | G-DualFastH2Refine | 0.7773 | 0.6783 | 0.6512 | 0.7054 | 2.41 | 415.75 | 459.96 | 4 | acc,lat,ckpt | Unknown CPU | acc:3 lat:3 |
| 5 | D-H2Refine | 0.7743 | 0.6739 | 0.6452 | 0.7025 | 1.73 | 577.45 | 903.60 | 4 | acc,lat,ckpt | Unknown CPU | acc:6 lat:6 |
| 6 | F-H2LiteRefine | 0.7699 | 0.6667 | 0.6312 | 0.7023 | 2.51 | 398.58 | 471.30 | 4 | acc,lat,ckpt | Unknown CPU | acc:5 lat:5 |
| 7 | C-H16H32Mamba | 0.7459 | 0.6342 | 0.6041 | 0.6643 | 2.92 | 342.36 | 398.68 | 4 | acc,lat,ckpt | Unknown CPU | acc:8 lat:8 |
| 8 | B-H32Mamba | 0.7397 | 0.6252 | 0.5960 | 0.6545 | 1.82 | 548.49 | 586.05 | 4 | acc,lat,ckpt | Unknown CPU | acc:9 lat:9 |
| 9 | A-NoMamba | 0.7389 | 0.6239 | 0.5926 | 0.6553 | 1.86 | 537.90 | 612.07 | 4 | acc,lat,ckpt | Unknown CPU | acc:10 lat:10 |

