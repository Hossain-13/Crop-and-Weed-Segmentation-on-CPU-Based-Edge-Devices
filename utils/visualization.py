"""Visualization helpers for semantic segmentation predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from data_pipeline.constants import CLASS_NAMES, DEFAULT_VIS_CHANNELS, IGNORE_INDEX, WEED_CLASS_INDICES


DEFAULT_PALETTE = {
    0: (0, 0, 0),          # background - black
    1: (0, 180, 0),        # crop - green
    2: (220, 20, 60),      # weed - red
    IGNORE_INDEX: (180, 180, 180),
}

DEFAULT_CLASS_NAMES = CLASS_NAMES
WEEDSGALORE_6_PALETTE = {
    0: (0, 0, 0),
    1: (0, 180, 0),
    2: (220, 20, 90),
    3: (245, 130, 48),
    4: (145, 30, 180),
    5: (0, 100, 220),
    IGNORE_INDEX: (180, 180, 180),
}
def build_palette(
    class_names: Iterable[str] | None = None,
    weed_class_indices: Iterable[int] | None = None,
    palette: dict[int, tuple[int, int, int]] | None = None,
) -> dict[int, tuple[int, int, int]]:
    if palette is not None:
        return dict(palette)
    names = [str(name).strip().lower() for name in (class_names or DEFAULT_CLASS_NAMES)]
    if names == ["background", "crop", "weed"]:
        return dict(DEFAULT_PALETTE)
    if names == ["background", "crop", "amaranth", "barnyard_grass", "quickweed", "weed_other"]:
        return dict(WEEDSGALORE_6_PALETTE)
    out = {IGNORE_INDEX: (180, 180, 180)}
    for idx, _ in enumerate(names):
        if idx == 0:
            out[idx] = (0, 0, 0)
        elif idx in set(weed_class_indices or []):
            out[idx] = ((220 + 37 * idx) % 256, (40 + 67 * idx) % 256, (70 + 97 * idx) % 256)
        else:
            out[idx] = ((30 + 53 * idx) % 256, (140 + 29 * idx) % 256, (60 + 83 * idx) % 256)
    return out


def parse_vis_channels(value: str | Sequence[int] | None, input_channels: int) -> tuple[int, int, int]:
    """
    Parse visualization channels.

    For WeedsGalore-style split bands, your dataset loader stacks:
    R, G, B, RE, NIR

    So natural RGB visualization should be:
    R, G, B = 0, 1, 2
    """
    if value is None:
        if input_channels >= 3:
            return DEFAULT_VIS_CHANNELS
        return (0, 0, 0)

    if isinstance(value, str):
        channels = tuple(int(x.strip()) for x in value.split(",") if x.strip())
    else:
        channels = tuple(int(x) for x in value)

    if len(channels) != 3:
        raise ValueError(f"--vis-channels must contain exactly 3 channel indices, got {channels}")

    for channel in channels:
        if channel < 0 or channel >= input_channels:
            raise ValueError(
                f"Visualization channel {channel} is invalid for input_channels={input_channels}"
            )

    return channels


def mask_to_color(
    mask: np.ndarray,
    palette: dict[int, tuple[int, int, int]] | None = None,
    class_names: Iterable[str] | None = None,
    weed_class_indices: Iterable[int] | None = None,
) -> Image.Image:
    """Convert class-index mask [H, W] to RGB color image."""
    palette = build_palette(class_names=class_names, weed_class_indices=weed_class_indices, palette=palette)
    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError(f"Expected mask shape [H, W], got {mask.shape}")

    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, rgb in palette.items():
        color[mask == class_id] = rgb

    return Image.fromarray(color, mode="RGB")


def tensor_image_to_pil(
    image_tensor: torch.Tensor,
    input_channels: int,
    vis_channels: tuple[int, int, int] = DEFAULT_VIS_CHANNELS,
) -> Image.Image:
    """
    Convert image tensor [C, H, W] to display RGB PIL image.

    Default vis_channels=(0,1,2) assumes dataset band order:
    R, G, B, RE, NIR
    """
    image = image_tensor.detach().cpu().float().numpy()

    if image.ndim != 3:
        raise ValueError(f"Expected image tensor [C,H,W], got shape {image.shape}")

    c, h, w = image.shape

    if c == 1:
        rgb = np.repeat(image, 3, axis=0)
    else:
        for channel in vis_channels:
            if channel >= c:
                raise ValueError(f"vis channel {channel} not available for image with {c} channels")
        rgb = image[list(vis_channels)]

    rgb = np.transpose(rgb, (1, 2, 0))

    # Display normalization only. This does not affect model input.
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)

    if rgb.max(initial=0.0) <= 1.0 and rgb.min(initial=0.0) >= 0.0:
        rgb = rgb * 255.0
    else:
        scaled = np.zeros_like(rgb, dtype=np.float32)
        for channel in range(3):
            band = rgb[:, :, channel]
            low = np.percentile(band, 1)
            high = np.percentile(band, 99)
            if high > low:
                scaled[:, :, channel] = (band - low) / (high - low) * 255.0
        rgb = scaled

    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def make_error_map(
    pred: np.ndarray,
    target: np.ndarray,
    weed_class_index: int = 2,
    weed_class_indices: Iterable[int] | None = None,
) -> Image.Image:
    """
    Error map:
    - black: correct
    - yellow: general wrong prediction
    - red: missed weed, target is weed but prediction is not weed
    - blue: false weed, prediction is weed but target is not weed
    """
    pred = np.asarray(pred)
    target = np.asarray(target)

    if pred.shape != target.shape:
        raise ValueError(f"Prediction and target shape mismatch: {pred.shape} vs {target.shape}")

    error = np.zeros((*target.shape, 3), dtype=np.uint8)

    valid = target != IGNORE_INDEX
    wrong = (pred != target) & valid
    error[wrong] = (255, 255, 0)

    weed_ids = tuple(weed_class_indices or WEED_CLASS_INDICES or (weed_class_index,))
    target_is_weed = np.isin(target, weed_ids) & valid
    pred_is_weed = np.isin(pred, weed_ids) & valid
    missed_weed = target_is_weed & ~pred_is_weed
    false_weed = ~target_is_weed & pred_is_weed
    species_confusion = target_is_weed & pred_is_weed & wrong

    error[missed_weed] = (255, 0, 0)
    error[false_weed] = (0, 100, 255)
    if len(weed_ids) > 1:
        error[species_confusion] = (160, 32, 240)

    return Image.fromarray(error, mode="RGB")


def make_overlay(image: Image.Image, color_mask: Image.Image, alpha: float = 0.45) -> Image.Image:
    """Overlay color segmentation mask on the input image."""
    image = image.convert("RGB")
    color_mask = color_mask.convert("RGB").resize(image.size, Image.Resampling.NEAREST)
    return Image.blend(image, color_mask, alpha)


def add_title(img: Image.Image, title: str, height: int = 30) -> Image.Image:
    """Add a small title bar above an image."""
    img = img.convert("RGB")
    canvas = Image.new("RGB", (img.width, img.height + height), (255, 255, 255))
    canvas.paste(img, (0, height))

    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(0, 0, 0))

    return canvas


def make_legend(
    class_names: Iterable[str] | None = None,
    palette: dict[int, tuple[int, int, int]] | None = None,
    width: int = 220,
    row_height: int = 28,
) -> Image.Image:
    """Create a color legend image."""
    palette = palette or DEFAULT_PALETTE
    class_names = list(class_names or DEFAULT_CLASS_NAMES)

    height = max(len(class_names), len(palette)) * row_height + 10
    legend = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(legend)

    for class_id, name in enumerate(class_names):
        color = palette.get(class_id, (180, 180, 180))
        y = 5 + class_id * row_height
        draw.rectangle([8, y + 4, 28, y + 24], fill=color)
        draw.text((36, y + 7), f"{class_id}: {name}", fill=(0, 0, 0))

    return legend


def make_comparison_panel(
    image: Image.Image,
    target_mask: np.ndarray,
    pred_mask: np.ndarray,
    filename: str,
    class_names: Iterable[str] | None = None,
    weed_class_index: int = 2,
    weed_class_indices: Iterable[int] | None = None,
    palette: dict[int, tuple[int, int, int]] | None = None,
) -> Image.Image:
    """
    Create side-by-side panel:
    Input | Ground Truth | Prediction | Error Map | Overlay | Legend
    """
    palette = build_palette(class_names=class_names, weed_class_indices=weed_class_indices, palette=palette)
    gt_color = mask_to_color(target_mask, palette=palette)
    pred_color = mask_to_color(pred_mask, palette=palette)
    error = make_error_map(
        pred_mask,
        target_mask,
        weed_class_index=weed_class_index,
        weed_class_indices=weed_class_indices,
    )
    overlay = make_overlay(image, pred_color)
    legend = make_legend(class_names, palette=palette)

    panels = [
        add_title(image, "Input image"),
        add_title(gt_color, "Ground truth"),
        add_title(pred_color, "Prediction"),
        add_title(error, "Error map"),
        add_title(overlay, "Prediction overlay"),
        add_title(legend, "Legend"),
    ]

    total_width = sum(panel.width for panel in panels)
    max_height = max(panel.height for panel in panels)

    canvas = Image.new("RGB", (total_width, max_height), (255, 255, 255))

    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width

    # Add filename at the bottom if possible.
    footer_height = 26
    final_canvas = Image.new("RGB", (canvas.width, canvas.height + footer_height), (255, 255, 255))
    final_canvas.paste(canvas, (0, 0))
    draw = ImageDraw.Draw(final_canvas)
    draw.text((8, canvas.height + 6), f"File: {filename}", fill=(0, 0, 0))

    return final_canvas


def save_prediction_visuals(
    image_tensor: torch.Tensor,
    target_mask: np.ndarray,
    pred_mask: np.ndarray,
    filename: str,
    output_root: Path,
    input_channels: int = 5,
    vis_channels: tuple[int, int, int] = DEFAULT_VIS_CHANNELS,
    class_names: Iterable[str] | None = None,
    weed_class_index: int = 2,
    weed_class_indices: Iterable[int] | None = None,
    palette: dict[int, tuple[int, int, int]] | None = None,
) -> None:
    """
    Save raw prediction, color masks, error map, overlay, and comparison panel.
    """
    output_root = Path(output_root)

    raw_dir = output_root / "raw_masks"
    pred_color_dir = output_root / "color_masks"
    gt_color_dir = output_root / "ground_truth_color"
    error_dir = output_root / "error_maps"
    overlay_dir = output_root / "overlays"
    comparison_dir = output_root / "comparisons"

    for directory in [
        raw_dir,
        pred_color_dir,
        gt_color_dir,
        error_dir,
        overlay_dir,
        comparison_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    stem = Path(str(filename)).stem

    image = tensor_image_to_pil(
        image_tensor=image_tensor,
        input_channels=input_channels,
        vis_channels=vis_channels,
    )

    palette = build_palette(class_names=class_names, weed_class_indices=weed_class_indices, palette=palette)
    pred_color = mask_to_color(pred_mask, palette=palette)
    gt_color = mask_to_color(target_mask, palette=palette)
    error_map = make_error_map(
        pred_mask,
        target_mask,
        weed_class_index=weed_class_index,
        weed_class_indices=weed_class_indices,
    )
    overlay = make_overlay(image, pred_color)

    comparison = make_comparison_panel(
        image=image,
        target_mask=target_mask,
        pred_mask=pred_mask,
        filename=stem,
        class_names=class_names,
        weed_class_index=weed_class_index,
        weed_class_indices=weed_class_indices,
        palette=palette,
    )

    Image.fromarray(pred_mask.astype(np.uint8)).save(raw_dir / f"{stem}_pred_raw.png")
    pred_color.save(pred_color_dir / f"{stem}_pred_color.png")
    gt_color.save(gt_color_dir / f"{stem}_gt_color.png")
    error_map.save(error_dir / f"{stem}_error.png")
    overlay.save(overlay_dir / f"{stem}_overlay.png")
    comparison.save(comparison_dir / f"{stem}_comparison.png")
