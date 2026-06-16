"""Loss functions used by the modular training pipeline."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from data_pipeline.constants import IGNORE_INDEX


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        DirectML-safe Dice loss.

        Avoids F.one_hot(), because torch-directml can fail on scatter/one_hot ops.
        logits:  [B, C, H, W]
        targets: [B, H, W]
        """
        probs = torch.softmax(logits, dim=1)
        num_classes = probs.shape[1]

        targets = targets.long()
        valid = targets != self.ignore_index

        dice_losses = []

        for cls in range(num_classes):
            pred_cls = probs[:, cls, :, :]

            target_cls = (targets == cls).float()
            valid_f = valid.float()

            pred_cls = pred_cls * valid_f
            target_cls = target_cls * valid_f

            inter = torch.sum(pred_cls * target_cls)
            union = torch.sum(pred_cls + target_cls)

            dice = (2.0 * inter + self.smooth) / (union + self.smooth)
            dice_losses.append(1.0 - dice)

        if not dice_losses:
            return torch.tensor(0.0, device=logits.device)

        return torch.stack(dice_losses).mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha: Sequence[float], gamma: float = 2.0, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        DirectML-safe focal loss.

        This avoids gather/one_hot/scatter-style indexing over the class
        dimension, which can be brittle with torch-directml.
        """
        probs = torch.softmax(logits, dim=1)
        valid = targets != self.ignore_index

        class_losses = []
        alpha = self.alpha.to(logits.device)
        for cls in range(probs.shape[1]):
            cls_mask = (targets == cls) & valid
            p_t = probs[:, cls, :, :]
            loss = -alpha[cls] * torch.pow(1 - p_t, self.gamma) * torch.log(p_t + 1e-8)
            class_losses.append(loss[cls_mask])

        loss = torch.cat(class_losses)
        if loss.numel() == 0:
            return torch.tensor(0.0, device=logits.device)
        return loss.mean()


class CEDiceLoss(nn.Module):
    """Stable default objective: weighted cross entropy plus DirectML-safe Dice."""

    def __init__(
        self,
        class_weights: Sequence[float],
        ignore_index: int = IGNORE_INDEX,
        label_smoothing: float = 0.0,
        dice_weight: float = 1.0,
    ):
        super().__init__()
        self.register_buffer("weights", torch.tensor(class_weights, dtype=torch.float32))
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.dice_weight = dice_weight
        self.dice = DiceLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets.long(),
            weight=self.weights.to(logits.device),
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
        return ce + self.dice_weight * self.dice(logits, targets)


class ComboLoss(nn.Module):
    """Old notebook objective: weighted CE + Dice + 0.5 Focal."""

    def __init__(
        self,
        class_weights: Sequence[float],
        ignore_index: int = IGNORE_INDEX,
        label_smoothing: float = 0.05,
        focal_weight: float = 0.5,
    ):
        super().__init__()
        self.register_buffer("weights", torch.tensor(class_weights, dtype=torch.float32))
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.focal_weight = focal_weight
        self.dice = DiceLoss(ignore_index=ignore_index)
        self.focal = FocalLoss(class_weights, gamma=2.0, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weights = self.weights.to(logits.device)
        ce = F.cross_entropy(
            logits,
            targets.long(),
            weight=weights,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
        return ce + self.dice(logits, targets) + self.focal_weight * self.focal(logits, targets)


class PaperDiceCELoss(nn.Module):
    """Frontiers paper objective: 0.8 Dice loss + 0.2 weighted CE."""

    def __init__(
        self,
        class_weights: Sequence[float],
        ignore_index: int = IGNORE_INDEX,
        label_smoothing: float = 0.0,
        dice_weight: float = 0.8,
        ce_weight: float = 0.2,
    ):
        super().__init__()
        self.register_buffer("weights", torch.tensor(class_weights, dtype=torch.float32))
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice = DiceLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets.long(),
            weight=self.weights.to(logits.device),
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
        return self.dice_weight * self.dice(logits, targets) + self.ce_weight * ce


def build_loss(
    name: str,
    class_weights: Sequence[float],
    ignore_index: int = IGNORE_INDEX,
    label_smoothing: float = 0.0,
    focal_weight: float = 0.5,
) -> nn.Module:
    key = name.lower()
    if key in {"combo", "combo_loss"}:
        return ComboLoss(
            class_weights,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            focal_weight=focal_weight,
        )
    if key in {"ce_dice", "cedice", "cross_entropy_dice"}:
        return CEDiceLoss(class_weights, ignore_index=ignore_index, label_smoothing=label_smoothing)
    if key in {"paper_dice_ce", "frontiers_dice_ce"}:
        return PaperDiceCELoss(class_weights, ignore_index=ignore_index, label_smoothing=label_smoothing)
    if key in {"ce", "cross_entropy"}:
        return nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32),
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
    if key == "dice":
        return DiceLoss(ignore_index=ignore_index)
    if key == "focal":
        return FocalLoss(class_weights, ignore_index=ignore_index)
    raise ValueError(f"Unknown loss '{name}'. Use combo, ce_dice, paper_dice_ce, ce, dice, or focal.")
