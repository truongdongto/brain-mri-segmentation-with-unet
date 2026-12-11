"""PyTorch Dataset for LGG MRI slices (Phase 3; 2.5D input added in Phase 5)."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from brainseg.data.index import CHANNEL_NAMES, read_image
from brainseg.data.preprocessing import get_scan_stats, normalize_image

FLAIR = CHANNEL_NAMES.index("FLAIR")
INPUT_MODES = ("2d", "flair_25d")


def neighbour_paths(slices: pd.DataFrame) -> pd.DataFrame:
    """Image paths of the slice below and above each slice of the same scan.

    Returns columns `below` and `above`, aligned with `slices`. Where the neighbour does not
    exist (first or last slice of a scan, or a gap in the numbering), the slice's own image is
    used instead, so every slice still gets three FLAIR channels.
    """
    order = slices.sort_values(["scan_id", "slice_idx"])
    by_scan = order.groupby("scan_id")
    neighbours = {}
    for name, step in (("below", 1), ("above", -1)):
        path = by_scan.image_path.shift(step)
        adjacent = by_scan.slice_idx.shift(step) == order.slice_idx - step
        neighbours[name] = path.where(adjacent, order.image_path)
    return pd.DataFrame(neighbours).loc[slices.index]


class BrainMRIDataset(Dataset):
    """The slices of one split, ready for a 2D segmentation model.

    Args:
        index: slice table from `build_slice_index` (may contain every patient).
        patient_ids: the patients of this split; only their slices are used.
        scan_stats: per-scan statistics from `load_or_compute_scan_stats`.
        transform: Albumentations pipeline from `build_transforms`, or None.
        clip: z-scores are clipped to [-clip, clip]; None disables clipping.
        input_mode: "2d": the stored channels of one slice (pre-contrast, FLAIR, post-contrast).
            "flair_25d": FLAIR of the slices below, at and above this one (2.5D). EDA: FLAIR
            carries the signal, 10 scans lack pre- or post-contrast, and small tumours sit at the
            top or bottom edge of a lesion, where the neighbouring slices give context.

    Attributes:
        slices: the rows of `index` this dataset serves, in item order, re-indexed 0..n-1.
            The DataLoader builds sampler weights from its `has_tumor` and `patient_id`.

    Each item is a dict:
        image: float32 tensor (3, H, W), augmented, then z-scored with its scan's statistics
            (in flair_25d mode all three channels use the scan's FLAIR statistics)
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
        input_mode: str = "2d",
    ) -> None:
        if input_mode not in INPUT_MODES:
            raise ValueError(f"Unknown input mode {input_mode!r}: use one of {INPUT_MODES}")
        keep = index.patient_id.isin(set(patient_ids))
        self.slices = index[keep].reset_index(drop=True)
        self.scan_stats = scan_stats
        self.transform = transform
        self.clip = clip
        self.input_mode = input_mode
        self.neighbours = neighbour_paths(self.slices) if input_mode == "flair_25d" else None

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, i: int) -> dict:
        row = self.slices.iloc[i]
        if self.neighbours is None:
            image = read_image(row.image_path)  # uint8 HxWx3, channels in stored order
        else:  # FLAIR of the slices below, at and above: still uint8 HxWx3
            below, above = self.neighbours.iloc[i]
            paths = (below, row.image_path, above)
            image = np.stack([read_image(path)[..., FLAIR] for path in paths], axis=-1)
        mask = (read_image(row.mask_path) > 0).astype(np.uint8)  # stored as 0/255 -> {0, 1}

        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]

        # Normalise after augmentation, with the statistics of this slice's own scan only:
        # no information from other scans (or other splits) reaches this image.
        mean, std = get_scan_stats(self.scan_stats, row.scan_id)
        if self.neighbours is not None:
            mean, std = np.full(3, mean[FLAIR]), np.full(3, std[FLAIR])
        image = normalize_image(image, mean, std, self.clip)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "mask": torch.from_numpy(mask[None].astype(np.float32)),
            "patient_id": row.patient_id,
            "scan_id": row.scan_id,
            "slice_idx": int(row.slice_idx),
        }
