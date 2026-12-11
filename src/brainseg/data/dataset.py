"""PyTorch Dataset for LGG MRI slices (Phase 3)."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from brainseg.data.index import read_image
from brainseg.data.preprocessing import get_scan_stats, normalize_image


class BrainMRIDataset(Dataset):
    """The slices of one split, ready for a 2D segmentation model.

    Args:
        index: slice table from `build_slice_index` (may contain every patient).
        patient_ids: the patients of this split; only their slices are used.
        scan_stats: per-scan statistics from `load_or_compute_scan_stats`.
        transform: Albumentations pipeline from `build_transforms`, or None.
        clip: z-scores are clipped to [-clip, clip]; None disables clipping.

    Attributes:
        slices: the rows of `index` this dataset serves, in item order, re-indexed 0..n-1.
            The DataLoader builds sampler weights from its `has_tumor` and `patient_id`.

    Each item is a dict:
        image: float32 tensor (3, H, W), augmented, then z-scored with its scan's statistics
        mask: float32 tensor (1, H, W) with values in {0, 1}
        patient_id, scan_id (str) and slice_idx (int): to rebuild 3D volumes in Phase 6
    """

    def __init__(
        self,
        index: pd.DataFrame,
        patient_ids: Iterable[str],
        scan_stats: pd.DataFrame,
        transform: Callable | None = None,
        clip: float | None = 5.0,
    ) -> None:
        keep = index.patient_id.isin(set(patient_ids))
        self.slices = index[keep].reset_index(drop=True)
        self.scan_stats = scan_stats
        self.transform = transform
        self.clip = clip

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, i: int) -> dict:
        row = self.slices.iloc[i]
        image = read_image(row.image_path)  # uint8 HxWx3, channels in stored order
        mask = (read_image(row.mask_path) > 0).astype(np.uint8)  # stored as 0/255 -> {0, 1}

        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]

        # Normalise after augmentation, with the statistics of this slice's own scan only:
        # no information from other scans (or other splits) reaches this image.
        mean, std = get_scan_stats(self.scan_stats, row.scan_id)
        image = normalize_image(image, mean, std, self.clip)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "mask": torch.from_numpy(mask[None].astype(np.float32)),
            "patient_id": row.patient_id,
            "scan_id": row.scan_id,
            "slice_idx": int(row.slice_idx),
        }
