"""Tumour size and shape features from binary masks, one patient volume at a time (Phase 7).

Units: the TIF images carry no pixel spacing or slice thickness, so sizes are counts of voxels
and pixels, not mm or mL. The ratios (solidity, eccentricity, circularity, extent) do not depend
on the unknown scale, so they compare better between patients and scanners.

Features of one patient (`FEATURES`):
- volume: tumour voxels in the whole scan.
- n_slices: slices that contain tumour.
- max_area: the largest tumour area on a single slice, in pixels.
- n_components: 3D connected components (26-connectivity, as in postprocess.py). More than one
  means a multifocal lesion, or a mask broken into pieces.
The next four are measured on the largest 2D component of the slice with the most tumour, where
the outline is the most reliable:
- solidity: area / area of the convex hull. 1 for a convex shape; lower for lobulated or
  irregular lesions.
- eccentricity: of the ellipse with the same second moments. 0 for a circle, towards 1 when
  elongated.
- circularity: 4πA / P², with P the perimeter from `skimage.measure.regionprops`. Highest for a
  disc (about 0.9 for a disc of radius 20 px: a pixelated outline overestimates the perimeter);
  lower for elongated shapes and irregular margins.
- extent: area / area of the bounding box.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from skimage import measure

from brainseg.data.index import read_image
from brainseg.postprocess import component_sizes, patient_rows

FEATURES = (
    "volume",
    "n_slices",
    "max_area",
    "n_components",
    "solidity",
    "eccentricity",
    "circularity",
    "extent",
)


def shape_features(volume: np.ndarray) -> dict[str, float]:
    """Features of one binary (D, H, W) volume. An empty volume gets 0 sizes and NaN shapes."""
    volume = np.asarray(volume, dtype=bool)
    if volume.ndim != 3:
        raise ValueError(f"Expected a (D, H, W) volume, got shape {volume.shape}")
    areas = volume.sum(axis=(1, 2))
    features: dict[str, float] = dict.fromkeys(FEATURES, np.nan)
    features.update(
        volume=int(areas.sum()),
        n_slices=int((areas > 0).sum()),
        max_area=int(areas.max(initial=0)),
        n_components=len(component_sizes(volume)),
    )
    if features["volume"] == 0:
        return features
    largest_slice = volume[int(areas.argmax())]
    regions = measure.regionprops(measure.label(largest_slice, connectivity=2))
    region = max(regions, key=lambda r: r.area)
    perimeter = region.perimeter
    features.update(
        solidity=float(region.solidity),
        eccentricity=float(region.eccentricity),
        circularity=float(4 * np.pi * region.area / perimeter**2) if perimeter > 0 else np.nan,
        extent=float(region.extent),
    )
    return features


def _table(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    table = pd.DataFrame.from_dict(rows, orient="index", columns=list(FEATURES))
    table.index.name = "patient_id"
    return table.sort_index()


def features_table(masks: np.ndarray, slices: pd.DataFrame) -> pd.DataFrame:
    """Features per patient from slice masks (e.g. a model's predictions).

    Args:
        masks: bool (N, H, W); row i belongs to `slices.iloc[i]`.
        slices: `patient_id` and `slice_idx` per row, in any order.
    """
    masks = np.asarray(masks, dtype=bool)
    if len(masks) != len(slices):
        raise ValueError(f"{len(masks)} masks but {len(slices)} rows in the slice table")
    return _table({patient: shape_features(masks[rows]) for patient, rows in patient_rows(slices)})


def ground_truth_features(
    index: pd.DataFrame, patient_ids: Iterable[str] | None = None
) -> pd.DataFrame:
    """Features of the manual masks, read from disk patient by patient.

    `index` is the slice table from `build_slice_index`; `patient_ids` restricts it.
    """
    if patient_ids is not None:
        index = index[index.patient_id.isin(set(patient_ids))]
    if index.mask_path.isna().any():
        raise ValueError("Some slices have no mask file")
    rows = {}
    for patient, slices in index.groupby("patient_id"):
        paths = slices.sort_values("slice_idx").mask_path
        rows[patient] = shape_features(np.stack([read_image(path) > 0 for path in paths]))
    return _table(rows)
