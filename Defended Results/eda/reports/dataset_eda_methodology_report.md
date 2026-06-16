# Dataset EDA Methodology Report

This report supports Chapter 4 methodology and explains why the thesis uses foreground-aware metrics.

## Source Roots

- WeedsGalore: `/mnt/f/THESIS IT IS/REWORKED/data/weedsgalore`
- PhenoBench: `/mnt/f/THESIS IT IS/REWORKED/data/phenobench`

## Label Policy

- Both datasets are collapsed to background/crop/weed for a shared semantic segmentation task.
- WeedsGalore keeps crop as class 1 and merges all weed species into class 2.
- PhenoBench merges partial crop into crop and partial weed into weed.
- Pixel accuracy should not be used as the main claim because background dominates many images.

## EDA Output Description Map

| ID | Output | What It Contains | How It Supports The Write-up |
| --- | --- | --- | --- |
| EDA-T1 | Dataset Overview Table | Dataset role, input channels, train/val/test split counts, label mapping, and thesis use. | Use this table to introduce why WeedsGalore is the primary multispectral edge-deployment dataset and why PhenoBench is used as the RGB generalization benchmark. |
| EDA-T2 | Class Distribution Table | Background/crop/weed pixel counts and percentages by dataset and split. | Use this table to justify foreground-aware metrics such as mIoU, foreground mIoU, crop IoU, and weed IoU instead of relying on pixel accuracy. |
| EDA-F1 | Dataset Sample And Label Mapping Panel | One combined figure with WeedsGalore and PhenoBench rows. | Use this figure to visually explain the raw input modalities, the collapsed 3-class target, and the overlay view used for crop-weed segmentation. |
| EDA-F2 | Split And Class Imbalance Figure | One combined multi-panel figure covering split counts, stacked class percentages, foreground percentage, and crop-vs-weed imbalance. | Use this figure to show that the datasets differ in scale and imbalance, so the methodology must report class-aware segmentation metrics. |

## EDA-F1 Panel Map

- WeedsGalore row: RGB preview, RE/NIR or false-color preview, 3-class mask, and overlay.
- PhenoBench row: RGB preview, collapsed 3-class mask view, and overlay.
- Main writing point: the thesis aligns both datasets into the same background/crop/weed task while preserving the difference between multispectral and RGB inputs.

## EDA-F2 Panel Map

- Panel A: train/val/test image counts for both datasets.
- Panel B: stacked class percentages for background/crop/weed.
- Panel C: foreground percentage and crop-vs-weed imbalance.
- Main writing point: background dominance and weed scarcity make class-wise IoU and foreground mIoU necessary for fair evaluation.

## Unexpected Labels

- WeedsGalore: none
- PhenoBench: none