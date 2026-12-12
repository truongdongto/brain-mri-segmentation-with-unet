"""Segmentation metrics (Phase 4).

Conventions (they change the reported numbers, so they are fixed here):
- A probability >= `threshold` counts as tumour. The threshold is tuned on the validation set
  only, never on test.
- Dice = 2TP / (2TP + FP + FN) and IoU = TP / (TP + FP + FN). When prediction and ground truth
  are both empty, both are 1.
- Headline metric: **3D Dice per patient**. TP/FP/FN are summed over all slices of a patient,
  then Dice is averaged over patients, so every patient counts equally whatever their number
  of slices (20-88) and empty slices cannot inflate the score.
- Also reported: mean Dice on tumour slices, the share of empty slices where the model
  predicts any tumour (false-alarm rate), and the mean Dice over all slices. The last one is
  shown to make the inflation by empty slices visible, not to select models.
Pixel accuracy is not reported: about 99% of pixels are background.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch


def _dice(tp, fp, fn):
    tp, fp, fn = (np.asarray(v, dtype=float) for v in (tp, fp, fn))
    denominator = 2 * tp + fp + fn
    return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 1.0)


def _iou(tp, fp, fn):
    tp, fp, fn = (np.asarray(v, dtype=float) for v in (tp, fp, fn))
    denominator = tp + fp + fn
    return np.where(denominator > 0, tp / np.maximum(denominator, 1), 1.0)


class SegmentationMeter:
    """Accumulates per-slice confusion counts over batches; reports slice and patient metrics.

    Usage: `update(logits, masks, patient_ids, slice_idx)` for every batch, then `compute()`.
    `slice_table()` and `patient_table()` give the details for error analysis.
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self._rows: list[dict] = []

    @torch.no_grad()
    def update(
        self,
        logits: torch.Tensor,
        masks: torch.Tensor,
        patient_ids: Sequence[str],
        slice_idx: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Add a batch of logits: a probability >= `threshold` counts as tumour."""
        preds = torch.sigmoid(logits.float()) >= self.threshold
        self.update_binary(preds, masks, patient_ids, slice_idx)

    @torch.no_grad()
    def update_binary(
        self,
        preds: torch.Tensor,
        masks: torch.Tensor,
        patient_ids: Sequence[str],
        slice_idx: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Add a batch of binary predictions (e.g. after post-processing); same shape as masks."""
        preds = preds.bool()
        targets = masks > 0.5
        dims = tuple(range(1, preds.ndim))
        counts = {
            "tp": (preds & targets).sum(dims),
            "fp": (preds & ~targets).sum(dims),
            "fn": (~preds & targets).sum(dims),
            "target_px": targets.sum(dims),
            "pred_px": preds.sum(dims),
        }
        counts = {k: v.cpu().tolist() for k, v in counts.items()}
        if slice_idx is None:
            slice_idx = [-1] * len(patient_ids)
        elif isinstance(slice_idx, torch.Tensor):
            slice_idx = slice_idx.tolist()
        for i, (patient, idx) in enumerate(zip(patient_ids, slice_idx, strict=True)):
            row = {"patient_id": patient, "slice_idx": int(idx)}
            row.update({k: int(v[i]) for k, v in counts.items()})
            self._rows.append(row)

    def slice_table(self) -> pd.DataFrame:
        """One row per slice: confusion counts, dice and iou."""
        table = pd.DataFrame(self._rows)
        table["dice"] = _dice(table.tp, table.fp, table.fn)
        table["iou"] = _iou(table.tp, table.fp, table.fn)
        return table

    def patient_table(self) -> pd.DataFrame:
        """One row per patient: counts summed over its slices, 3D dice and iou."""
        table = (
            pd.DataFrame(self._rows)
            .groupby("patient_id")
            .agg(
                n_slices=("tp", "size"),
                tp=("tp", "sum"),
                fp=("fp", "sum"),
                fn=("fn", "sum"),
                target_px=("target_px", "sum"),
                pred_px=("pred_px", "sum"),
            )
        )
        table["dice"] = _dice(table.tp, table.fp, table.fn)
        table["iou"] = _iou(table.tp, table.fp, table.fn)
        return table

    def compute(self) -> dict[str, float]:
        """Headline and secondary metrics as plain floats."""
        if not self._rows:
            raise ValueError("No batches were added to the meter")
        slices, patients = self.slice_table(), self.patient_table()
        tumour = slices[slices.target_px > 0]
        empty = slices[slices.target_px == 0]
        tp, fp, fn = slices.tp.sum(), slices.fp.sum(), slices.fn.sum()
        return {
            "dice_3d": float(patients.dice.mean()),
            "iou_3d": float(patients.iou.mean()),
            "dice_tumour_slices": float(tumour.dice.mean()) if len(tumour) else float("nan"),
            "empty_fp_rate": float((empty.pred_px > 0).mean()) if len(empty) else float("nan"),
            "dice_all_slices": float(slices.dice.mean()),
            "dice_pixels": float(_dice(tp, fp, fn)),
        }
