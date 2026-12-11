"""Segmentation losses, selected by `cfg.train.loss` (Phase 4).

All losses take raw logits and {0, 1} masks of shape (B, 1, H, W) and compute in float32, so
they stay accurate when the forward pass runs in float16 (mixed precision).

EDA: 65% of slices contain no tumour and tumour is 3% of the pixels of tumour slices. Plain
BCE is dominated by easy background pixels; a Dice term measures overlap directly and does not
care how many background pixels there are. The baseline (`bce_dice`) adds the two: BCE gives
smooth per-pixel gradients, Dice keeps the focus on the tumour.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - soft Dice, with all pixels of the batch pooled together.

    Pooling over the batch instead of averaging per slice matters here: on an empty slice the
    per-slice Dice is either 1 or 0 depending on a few stray pixels, which makes the
    gradient very noisy. `eps` keeps an all-empty batch with an all-empty prediction at 0.
    """
    probs = torch.sigmoid(logits.float())
    targets = targets.float()
    intersection = (probs * targets).sum()
    return 1 - (2 * intersection + eps) / (probs.sum() + targets.sum() + eps)


class BCELoss(nn.Module):
    """Binary cross-entropy on logits."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits.float(), targets.float())


class DiceLoss(nn.Module):
    """Soft Dice loss over the whole batch."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return soft_dice_loss(logits, targets)


class BCEDiceLoss(nn.Module):
    """bce_weight * BCE + dice_weight * soft Dice: the baseline loss."""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits, targets = logits.float(), targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        return self.bce_weight * bce + self.dice_weight * soft_dice_loss(logits, targets)


class FocalTverskyLoss(nn.Module):
    """(1 - Tversky index) ** gamma (Abraham & Khan, 2019), for small lesions (Phase 5).

    Tversky index = TP / (TP + alpha * FN + beta * FP): alpha > beta penalises missed tumour
    more than false alarms; gamma < 1 boosts the loss of hard examples with a low index.
    """

    def __init__(
        self, alpha: float = 0.7, beta: float = 0.3, gamma: float = 0.75, eps: float = 1.0
    ) -> None:
        super().__init__()
        self.alpha, self.beta, self.gamma, self.eps = alpha, beta, gamma, eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        targets = targets.float()
        tp = (probs * targets).sum()
        fn = ((1 - probs) * targets).sum()
        fp = (probs * (1 - targets)).sum()
        tversky = (tp + self.eps) / (tp + self.alpha * fn + self.beta * fp + self.eps)
        return (1 - tversky) ** self.gamma


def build_loss(cfg: DictConfig) -> nn.Module:
    """Create the loss named by `cfg.train.loss`."""
    name = cfg.train.loss
    if name == "bce":
        return BCELoss()
    if name == "dice":
        return DiceLoss()
    if name == "bce_dice":
        return BCEDiceLoss(cfg.train.bce_weight, cfg.train.dice_weight)
    if name == "focal_tversky":
        ft = cfg.train.focal_tversky
        return FocalTverskyLoss(ft.alpha, ft.beta, ft.gamma)
    raise ValueError(f"Unknown loss {name!r}: use bce, dice, bce_dice or focal_tversky")
