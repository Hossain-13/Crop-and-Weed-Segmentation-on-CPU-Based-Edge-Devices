# Label Map Notes

Use this folder for explicit raw-label to benchmark-label mappings that should
not be guessed from filenames or colors.

## CropAndWeed

`cropandweed_3class` uses the official `CropOrWeed2` mapped masks from
`cnw/utilities/datasets.py`. In that variant, `0` is crop, `1` is weed, and
`2` is background/unmapped; the organizer remaps those to the project order
`0` background, `1` crop, `2` weed.

`cropandweed_crop_weed_mapping.example.csv` is a template only for future
custom mappings or multiclass/species work.

The collapsed 3-class target ids are:

- `0`: background
- `1`: crop
- `2`: weed
- `255`: ignore
