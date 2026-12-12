"""Post-processing of predicted masks, one patient volume at a time (Phase 6).

The slices of a patient are stacked in slice order into a 3D volume, and connected components
are found in 3D with full (26-)connectivity, so a lesion that shifts by a pixel between
neighbouring slices stays one component. Each patient has exactly one scan (EDA), so a patient's
slices form one volume. Three methods, to be chosen on the validation set only:

- `none`: the thresholded prediction as is.
- `largest_component`: keep only the largest 3D component. EDA: in all 110 scans the tumour forms
  one contiguous block of slices, so any other component is most likely a false alarm. It has no
  parameter, but it would also delete a genuine second lesion.
- `min_size`: remove 3D components smaller than `min_size` voxels. The default, 250, is about
  three times the median false alarm on empty validation slices in Phase 5 (about 87 px), and
  far below the smallest whole tumour in the dataset (about 1.9k voxels, EDA). A tumour that is
  predicted in fragments can lose its small pieces, so N is tuned on validation.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

METHODS = ("none", "largest_component", "min_size")
MIN_SIZE = 250
CONNECTIVITY = ndi.generate_binary_structure(3, 3)  # 26 neighbours: faces, edges and corners


def _check_method(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"Unknown post-processing {method!r}: use one of {METHODS}")


def component_sizes(volume: np.ndarray) -> np.ndarray:
    """Sizes in voxels of the 3D connected components of a binary (D, H, W) volume."""
    labels, n = ndi.label(np.asarray(volume, dtype=bool), structure=CONNECTIVITY)
    return np.bincount(labels.ravel(), minlength=n + 1)[1:]


def postprocess_volume(
    volume: np.ndarray, method: str = "none", min_size: int = MIN_SIZE
) -> np.ndarray:
    """Apply `method` to one binary (D, H, W) volume; returns a new bool array."""
    _check_method(method)
    volume = np.asarray(volume, dtype=bool)
    if method == "none" or not volume.any():
        return volume.copy()
    labels, n = ndi.label(volume, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    sizes[0] = 0  # label 0 is the background
    if method == "largest_component":
        keep = np.zeros(n + 1, dtype=bool)
        keep[sizes.argmax()] = True
    else:
        keep = sizes >= min_size
        keep[0] = False
    return keep[labels]


def patient_rows(slices: pd.DataFrame) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (patient_id, row positions in `slices`, sorted by slice_idx) for each patient.

    Stacking `masks[rows]` gives the patient's volume, slices in order. Raises if a patient has
    the same slice index twice.
    """
    slice_idx = slices.slice_idx.to_numpy()
    for patient, rows in slices.groupby("patient_id", sort=False).indices.items():
        rows = rows[np.argsort(slice_idx[rows], kind="stable")]
        if len(np.unique(slice_idx[rows])) != len(rows):
            raise ValueError(f"Patient {patient} has the same slice index more than once")
        yield patient, rows


def postprocess_slices(
    masks: np.ndarray, slices: pd.DataFrame, method: str = "none", min_size: int = MIN_SIZE
) -> np.ndarray:
    """Post-process binary slice masks patient by patient.

    Args:
        masks: bool (N, H, W); row i belongs to `slices.iloc[i]`.
        slices: table with `patient_id` and `slice_idx` per row, in any order.

    Each patient's slices are stacked in `slice_idx` order into one volume, processed with
    `postprocess_volume`, and written back to their original rows. Components never cross
    patients.
    """
    _check_method(method)
    masks = np.asarray(masks, dtype=bool)
    if len(masks) != len(slices):
        raise ValueError(f"{len(masks)} masks but {len(slices)} rows in the slice table")
    if method == "none":
        return masks.copy()
    out = np.empty_like(masks)
    for _, rows in patient_rows(slices):
        out[rows] = postprocess_volume(masks[rows], method, min_size)
    return out
