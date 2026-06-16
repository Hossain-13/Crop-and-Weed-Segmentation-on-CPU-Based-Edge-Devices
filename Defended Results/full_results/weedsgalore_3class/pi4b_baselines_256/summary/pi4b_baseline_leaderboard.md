# Pi4B Baseline Model Leaderboard

Generated: 2026-06-05T11:10:25
Eval result folder: `results/weedsgalore_3class/pi4b_baselines_256`
Host machine: `aarch64`
Required latency threads: `4`
Filter: `ONLY=ft256`, `MATCH=<none>`

This leaderboard is built only from the isolated Pi baseline eval folder above. It reads each CSV from bottom to top and takes the newest valid CPU/shape/thread row, so repeated runs in the same folder use the latest valid row.

| Rank | Model | Res | mIoU | FG mIoU | Crop IoU | Weed IoU | FPS | Mean ms | P95 ms | Threads | Status | CPU | CSV rows |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | LightM-UNet-Agri | 256 | 0.7849 | 0.6894 | 0.6707 | 0.7082 | 0.46 | 2175.75 | 2236.04 | 4 | acc,lat,ckpt | Unknown CPU | acc:7 lat:7 |
| 2 | LMCSNet-Agri | 256 | 0.7848 | 0.6890 | 0.6699 | 0.7081 | 0.21 | 4668.59 | 4752.81 | 4 | acc,lat,ckpt | Unknown CPU | acc:8 lat:8 |
| 3 | EGCM-UNet-Agri | 256 | 0.7776 | 0.6784 | 0.6490 | 0.7078 | 0.29 | 3417.22 | 3510.68 | 4 | acc,lat,ckpt | Unknown CPU | acc:3 lat:3 |
| 4 | Milioto-Bonnet-Agri | 256 | 0.7715 | 0.6696 | 0.6370 | 0.7023 | 0.86 | 1166.71 | 1218.07 | 4 | acc,lat,ckpt | Unknown CPU | acc:9 lat:9 |
| 5 | Frontiers Attention-Lite | 256 | 0.7566 | 0.6478 | 0.6130 | 0.6827 | 4.14 | 241.82 | 289.26 | 4 | acc,lat,ckpt | Unknown CPU | acc:5 lat:5 |
| 6 | HCTNet-Agri | 256 | 0.7425 | 0.6282 | 0.5918 | 0.6646 | 1.22 | 821.80 | 896.71 | 4 | acc,lat,ckpt | Unknown CPU | acc:6 lat:6 |
| 7 | STDC-Seg-Agri | 256 | 0.7390 | 0.6237 | 0.5918 | 0.6557 | 3.72 | 269.04 | 336.20 | 4 | acc,lat,ckpt | Unknown CPU | acc:13 lat:13 |
| 8 | DDRNet-Slim-Agri | 256 | 0.7356 | 0.6191 | 0.5841 | 0.6541 | 6.75 | 148.15 | 219.45 | 4 | acc,lat,ckpt | Unknown CPU | acc:2 lat:2 |
| 9 | PIDNet-S-Agri | 256 | 0.7339 | 0.6167 | 0.5857 | 0.6478 | 6.15 | 162.48 | 219.33 | 4 | acc,lat,ckpt | Unknown CPU | acc:10 lat:10 |
| 10 | PP-LiteSeg-Agri | 256 | 0.7154 | 0.5895 | 0.5415 | 0.6375 | 7.00 | 142.94 | 208.70 | 4 | acc,lat,ckpt | Unknown CPU | acc:11 lat:11 |
| 11 | ResLMFFNet-Agri | 256 | 0.7014 | 0.5702 | 0.5195 | 0.6209 | 1.79 | 558.62 | 614.23 | 4 | acc,lat,ckpt | Unknown CPU | acc:12 lat:12 |
| 12 | BiSeNetV2-Agri | 256 | 0.6716 | 0.5300 | 0.4789 | 0.5811 | 4.90 | 204.01 | 279.74 | 4 | acc,lat,ckpt | Unknown CPU | acc:1 lat:1 |
| 13 | Fast-SCNN-Agri | 256 | 0.6520 | 0.5019 | 0.4410 | 0.5629 | 4.71 | 212.41 | 260.87 | 4 | acc,lat,ckpt | Unknown CPU | acc:4 lat:4 |
