"""Per-scan intensity normalisation (Phase 3).

EDA: FLAIR brightness differs about 4.5x between scans and the source institution does not
explain it, so every scan is z-scored with its own statistics, computed inside the head region
and pooled over all of its slices. A scan only ever uses its own statistics, so nothing leaks
between train, val and test. Per-slice statistics would be unstable on the near-empty slices
at the top of the head.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from brainseg.data.index import read_image

HEAD_THRESHOLD = 10
MEAN_COLUMNS = ["mean_0", "mean_1", "mean_2"]
STD_COLUMNS = ["std_0", "std_1", "std_2"]


def head_region(image: np.ndarray, threshold: float = HEAD_THRESHOLD) -> np.ndarray:
    """Boolean HxW mask of the head: any channel above the background level, holes filled."""
    return ndi.binary_fill_holes(image.max(axis=-1) > threshold)


def image_stats(
    images: Iterable[np.ndarray], threshold: float = HEAD_THRESHOLD
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of each channel inside the head region, pooled over the HxWx3 `images` of one
    scan (the slices of a scan on disk, or a scan uploaded to the demo)."""
    total, total_sq, count = np.zeros(3), np.zeros(3), 0
    for image in images:
        pixels = image[head_region(image, threshold)].astype(np.float64)
        total += pixels.sum(axis=0)
        total_sq += np.square(pixels).sum(axis=0)
        count += len(pixels)
    if count == 0:
        raise ValueError("No head pixels in the scan; check the head threshold")
    mean = total / count
    return mean, np.sqrt(np.maximum(total_sq / count - mean**2, 0.0))


def compute_scan_stats(index: pd.DataFrame, threshold: float = HEAD_THRESHOLD) -> pd.DataFrame:
    """Mean and std of each channel inside the head region, pooled over all slices of a scan.

    Returns one row per scan_id with columns mean_0..mean_2, std_0..std_2 and head_threshold.
    """
    rows = []
    for scan_id, paths in index.groupby("scan_id").image_path:
        try:
            mean, std = image_stats((read_image(path) for path in paths), threshold)
        except ValueError as error:
            raise ValueError(f"Scan {scan_id}: {error}") from error
        rows.append(
            {
                "scan_id": scan_id,
                **dict(zip(MEAN_COLUMNS, mean, strict=True)),
                **dict(zip(STD_COLUMNS, std, strict=True)),
            }
        )
    stats = pd.DataFrame(rows).set_index("scan_id")
    stats["head_threshold"] = threshold
    return stats


def load_or_compute_scan_stats(
    index: pd.DataFrame, path: str | Path, threshold: float = HEAD_THRESHOLD
) -> pd.DataFrame:
    """Read cached statistics from `path`, or compute them and write the cache.

    The cache is reused only if it covers every scan in `index` and used the same threshold.
    """
    path = Path(path)
    if path.exists():
        cached = pd.read_csv(path, index_col="scan_id")
        covers = set(index.scan_id) <= set(cached.index)
        if covers and (cached.head_threshold == threshold).all():
            return cached
    stats = compute_scan_stats(index, threshold)
    path.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(path)
    return stats


def get_scan_stats(stats: pd.DataFrame, scan_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel (mean, std) of one scan, each a float32 array of shape (3,)."""
    row = stats.loc[scan_id]
    return row[MEAN_COLUMNS].to_numpy(np.float32), row[STD_COLUMNS].to_numpy(np.float32)


def normalize_image(
    image: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float | None = 5.0
) -> np.ndarray:
    """Z-score an HxWx3 image channel by channel, then clip to [-clip, clip] (None: no clip).

    Returns float32 HxWx3. Background pixels end up at a near-constant negative value per scan.
    """
    std = np.maximum(np.asarray(std, np.float32), 1e-6)
    out = (image.astype(np.float32) - np.asarray(mean, np.float32)) / std
    return np.clip(out, -clip, clip) if clip else out
