# Raspberry Pi Edge Evaluation Report

Last updated: 2026-05-21T17:25:54

This report summarizes Raspberry Pi-style proxy inference runs from the isolated `raspberry_eval/` workspace.

> Important: these are local x86 CPU-constrained proxy results unless a profile is explicitly marked as real Raspberry Pi hardware. They are useful for repeatable thesis comparisons, but final deployment claims should be validated on an actual Raspberry Pi 5 16GB.

## Selected Scope

- Datasets: `weedsgalore_3class, phenobench_3class`
- Profiles: `rpi5_16gb_proxy`
- Models: `kunet_resnet18_bottleneck_d1, unet_mobilenet_v2, unet_mobilenetv3_large, deeplabv3_mobilenetv3_large, lraspp_mobilenetv3_large, pidnet_s, unet_efficientnet_b0, fpn_efficientnet_b0, deeplabv3plus_efficientnet_b0, mambaout_femto_fpn, mambaout_tiny_fpn, agri_mamba_lite_xs, agri_mamba_lite_s, agri_mamba_lite_m, unet_resnet34`
- Status manifest: `raspberry_eval/manifests/run_20260521_170506_status.csv`

## Device Profiles

| profile | target | threads | batch | memory_gb | type |
| --- | --- | --- | --- | --- | --- |
| rpi5_16gb_proxy | Raspberry Pi 5 16GB | 4 | 1 | 16 | local_x86_cpu_constrained |

## Edge Leaderboards

### weedsgalore_3class

| model | model_family | device_profile | foreground_mIoU | mIoU | crop_iou | weed_iou | mean_ms | fps_mean | params_million | model_size_mb | edge_tradeoff_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kunet_resnet18_bottleneck_d1 | thesis_cnn_mamba | rpi5_16gb_proxy | 0.7016100279406294 | 0.7932622276519843 | 0.6793549755994059 | 0.7238650802818528 | 131.6965865700331 | 7.59321122926921 | 15.698 | 59.882 | 0.908186 |
| unet_resnet34 | strong_cpu_reference | rpi5_16gb_proxy | 0.5970126378937725 | 0.722095473119011 | 0.5712700063376016 | 0.6227552694499433 | 146.79554946999815 | 6.812195625892449 | 24.443 | 93.242 | 0.778954 |
| unet_mobilenet_v2 | mobile_cnn | rpi5_16gb_proxy | 0.5404761345094549 | 0.6842317966240774 | 0.4758018278259398 | 0.6051504411929699 | 115.19940596003835 | 8.680600317912152 | 6.630 | 25.291 | 0.759391 |
| mambaout_tiny_fpn | mamba_style_baseline | rpi5_16gb_proxy | 0.5927655831200694 | 0.71461434719727 | 0.5611074617577451 | 0.6244237044823938 | 264.5434251900406 | 3.7800977260411144 | 23.657 | 90.242 | 0.681107 |
| mambaout_femto_fpn | mamba_style_baseline | rpi5_16gb_proxy | 0.3900889906617385 | 0.5622459741028224 | 0.27461876259512136 | 0.5055592187283557 | 92.52553991996137 | 10.80782669158206 | 6.487 | 24.746 | 0.631865 |
| deeplabv3_mobilenetv3_large | mobile_cnn | rpi5_16gb_proxy | 0.24726827613013197 | 0.46636690516145035 | 0.1946563079850507 | 0.2998802442752132 | 55.31407707000653 | 18.078580588705858 | 11.021 | 42.042 | 0.469805 |
| deeplabv3plus_efficientnet_b0 | efficient_cnn | rpi5_16gb_proxy | 0.292453159438923 | 0.4842605262844443 | 0.29838322885760815 | 0.28652309002023785 | 107.87488634995498 | 9.269998178778312 | 4.909 | 18.725 | 0.449938 |
| unet_efficientnet_b0 | efficient_cnn | rpi5_16gb_proxy | 0.2736032306604327 | 0.4797531500712409 | 0.2622259069894173 | 0.2849805543314481 | 130.69604426998922 | 7.651340984232243 | 6.252 | 23.851 | 0.418344 |
| lraspp_mobilenetv3_large | mobile_cnn | rpi5_16gb_proxy | 0.08327224099887884 | 0.19828668006815517 | 0.07162075311951804 | 0.09492372887823962 | 32.212506120004036 | 31.04384353935746 | 3.219 | 12.279 | 0.282827 |
| agri_mamba_lite_xs | thesis_lite_mamba | rpi5_16gb_proxy | 0.11280115906437321 | 0.07520077270958214 | 0.18894689903756828 | 0.03665541909117813 | 34.43579696002416 | 29.039548617413452 | 0.300 | 1.144 | 0.272053 |
| agri_mamba_lite_s | thesis_lite_mamba | rpi5_16gb_proxy | 0.06567052431532779 | 0.3482017600638619 | 0.13134104863065557 | 0.0 | 45.308774639997864 | 22.07078006292441 | 0.504 | 1.922 | 0.214813 |
| pidnet_s | lightweight_segmentation | rpi5_16gb_proxy | 0.009954361882058385 | 0.00663624125470559 | 0.01990872376411677 | 0.0 | 18.95411682005033 | 52.75898684670788 | 3.093 | 11.8 | 0.200029 |
| agri_mamba_lite_m | thesis_lite_mamba | rpi5_16gb_proxy | 0.022112531364420852 | 0.2988817682490972 | 0.0011559047856315 | 0.04306915794321021 | 85.58829507000155 | 11.683840637111805 | 1.285 | 4.903 | 0.174498 |
| unet_mobilenetv3_large | mobile_cnn | rpi5_16gb_proxy | 0.035442440636157854 | 0.024035219211186825 | 0.018079912832154432 | 0.052804968440161276 | 104.28439682998942 | 9.589162237091509 | 6.686 | 25.507 | 0.172652 |
| fpn_efficientnet_b0 | efficient_cnn | rpi5_16gb_proxy | 0.009910523078767811 | 0.006718827746374344 | 0.019817127431905196 | 3.9187256304249855e-06 | 104.86659987000166 | 9.535924700902425 | 5.760 | 21.974 | 0.130038 |

### phenobench_3class

| model | model_family | device_profile | foreground_mIoU | mIoU | crop_iou | weed_iou | mean_ms | fps_mean | params_million | model_size_mb | edge_tradeoff_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kunet_resnet18_bottleneck_d1 | thesis_cnn_mamba | rpi5_16gb_proxy | 0.7878335759942521 | 0.8554940044457288 | 0.9289967382925042 | 0.646670413696 | 128.2882252699983 | 7.794947649290318 | 15.691 | 59.858 | 0.915029 |
| unet_mobilenet_v2 | mobile_cnn | rpi5_16gb_proxy | 0.506612501768717 | 0.656850371396973 | 0.8853233593335315 | 0.1279016442039024 | 117.5240806399961 | 8.508894471280616 | 6.629 | 25.289 | 0.484055 |
| unet_resnet34 | strong_cpu_reference | rpi5_16gb_proxy | 0.5131130636334332 | 0.6579845214563168 | 0.9208733738282817 | 0.10535275343858484 | 137.3596475699742 | 7.2801584576764204 | 24.437 | 93.218 | 0.456342 |
| mambaout_femto_fpn | mamba_style_baseline | rpi5_16gb_proxy | 0.4660361775443152 | 0.6133884305394217 | 0.8658883991008841 | 0.06618395598774633 | 94.11494861005849 | 10.625304638301905 | 6.487 | 24.744 | 0.450159 |
| mambaout_tiny_fpn | mamba_style_baseline | rpi5_16gb_proxy | 0.4930430885073694 | 0.6382514559759176 | 0.9036477149364581 | 0.08243846207828061 | 246.99108699000135 | 4.048729094586648 | 23.656 | 90.239 | 0.326238 |
| agri_mamba_lite_xs | thesis_lite_mamba | rpi5_16gb_proxy | 0.0 | 0.29972887412635035 | 0.0 | 0.0 | 40.60300485999505 | 24.628719067668577 | 0.299 | 1.142 | 0.200000 |

## Skipped Or Incomplete Runs

| dataset | device_profile | model | status | reason |
| --- | --- | --- | --- | --- |
| phenobench_3class | rpi5_16gb_proxy | unet_mobilenetv3_large | skipped | missing checkpoint |
| phenobench_3class | rpi5_16gb_proxy | deeplabv3_mobilenetv3_large | skipped | missing checkpoint |
| phenobench_3class | rpi5_16gb_proxy | lraspp_mobilenetv3_large | skipped | missing checkpoint |
| phenobench_3class | rpi5_16gb_proxy | pidnet_s | skipped | missing checkpoint |
| phenobench_3class | rpi5_16gb_proxy | unet_efficientnet_b0 | skipped | missing checkpoint |
| phenobench_3class | rpi5_16gb_proxy | fpn_efficientnet_b0 | skipped | missing checkpoint |
| phenobench_3class | rpi5_16gb_proxy | deeplabv3plus_efficientnet_b0 | skipped | missing checkpoint |
| phenobench_3class | rpi5_16gb_proxy | agri_mamba_lite_s | skipped | missing checkpoint |
| phenobench_3class | rpi5_16gb_proxy | agri_mamba_lite_m | skipped | missing checkpoint |

## Interpretation Notes

- `mean_ms` and `fps_mean` are CPU-only batch-1 latency values from the selected proxy profile.
- `edge_tradeoff_score` is computed per dataset/profile using normalized foreground mIoU, weed IoU, and latency.
- The score is for ranking within the current run; raw accuracy and latency should be reported alongside it.
- The first deployment conclusion should focus on `rpi5_16gb_proxy`; single-core and Pi 4 profiles are sensitivity checks.
