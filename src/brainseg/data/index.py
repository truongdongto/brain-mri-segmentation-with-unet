"""Index of the LGG dataset: one row per image/mask slice.

Expected layout of the Kaggle archive (verify it in the EDA):

    kaggle_3m/
        TCGA_CS_4941_19960909/                 one folder per scan: <patient id>_<scan date>
            TCGA_CS_4941_19960909_1.tif        256x256x3 slice
            TCGA_CS_4941_19960909_1_mask.tif   mask of the same slice
        data.csv

Phase 2 (EDA) uses the index to describe the data; Phase 3 builds the Dataset and the
patient-level split on top of it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from skimage import io

# Channel order of every slice, as documented with the dataset; verify it in the EDA.
CHANNEL_NAMES = ("pre-contrast", "FLAIR", "post-contrast")


def patient_id_from_scan(scan_id: str) -> str:
    """`TCGA_CS_4941_19960909` -> `TCGA_CS_4941` (drop the scan date)."""
    parts = scan_id.split("_")
    if len(parts) != 4 or parts[0] != "TCGA" or not parts[3].isdigit():
        raise ValueError(f"Unexpected scan folder name: {scan_id!r}")
    return "_".join(parts[:3])


def read_image(path: str | Path) -> np.ndarray:
    """Read a slice or mask exactly as stored: no scaling, no channel reordering.

    Avoid cv2.imread for these files: it returns the channels in BGR order.
    """
    return io.imread(path)


def build_slice_index(data_dir: str | Path, with_mask_stats: bool = True) -> pd.DataFrame:
    """Scan `data_dir` and return one row per slice, ordered by scan and slice number.

    Columns: patient_id, scan_id, slice_idx, image_path, mask_path (None if the mask is
    missing) and, with `with_mask_stats`, tumor_area (non-zero mask pixels) and has_tumor.
    Slices are sorted numerically (2 before 10), which matters when stacking them in 3D.
    """
    data_dir = Path(data_dir)
    rows = []
    for scan_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        scan_id = scan_dir.name
        patient_id = patient_id_from_scan(scan_id)
        for image_path in scan_dir.glob(f"{scan_id}_*.tif"):
            if image_path.stem.endswith("_mask"):
                continue
            slice_str = image_path.stem.removeprefix(f"{scan_id}_")
            if not slice_str.isdigit():
                raise ValueError(f"Unexpected slice file name: {image_path.name!r}")
            mask_path = image_path.with_name(f"{image_path.stem}_mask.tif")
            rows.append(
                {
                    "patient_id": patient_id,
                    "scan_id": scan_id,
                    "slice_idx": int(slice_str),
                    "image_path": str(image_path),
                    "mask_path": str(mask_path) if mask_path.exists() else None,
                }
            )
    if not rows:
        raise FileNotFoundError(f"No slices found in {data_dir}")

    index = pd.DataFrame(rows).sort_values(["scan_id", "slice_idx"], ignore_index=True)
    if with_mask_stats:
        areas = [np.count_nonzero(read_image(p)) if p else pd.NA for p in index["mask_path"]]
        index["tumor_area"] = pd.array(areas, dtype="Int64")
        index["has_tumor"] = index["tumor_area"].fillna(0) > 0
    return index


def scan_summary(
    index: pd.DataFrame, n_volume_bins: int = 3, min_site_scans: int = 5
) -> pd.DataFrame:
    """One row per scan: scan_id, patient_id, institution, n_slices, n_tumor_slices,
    tumor_volume (tumour pixels over all slices), volume_bin and strata.

    - `institution`: the site code inside the patient ID (TCGA_<site>_<id>).
    - `volume_bin`: equal-sized groups by tumour volume (tertiles by default: small / medium /
      large).
    - `strata`: volume_bin x institution, the default stratification key of the patient split.
      Stratifying on volume alone left a whole site out of val or test (e.g. FG with seed 42).
      Sites with fewer than `min_site_scans` scans (EZ has 1) join the largest site, because
      every stratum needs at least 2 members.
    """
    scans = index.groupby("scan_id").agg(
        patient_id=("patient_id", "first"),
        n_slices=("slice_idx", "size"),
        n_tumor_slices=("has_tumor", "sum"),
        tumor_volume=("tumor_area", "sum"),
    )
    scans["n_tumor_slices"] = scans.n_tumor_slices.astype(int)
    scans["tumor_volume"] = scans.tumor_volume.astype(int)
    scans["institution"] = scans.patient_id.str.split("_").str[1]
    labels = (
        ["small", "medium", "large"]
        if n_volume_bins == 3
        else [f"q{i + 1}" for i in range(n_volume_bins)]
    )
    # Rank first so that ties never produce duplicate bin edges.
    ranks = scans.tumor_volume.rank(method="first")
    scans["volume_bin"] = pd.qcut(ranks, q=n_volume_bins, labels=labels)
    site_counts = scans.institution.value_counts()
    site = scans.institution.where(
        scans.institution.map(site_counts) >= min_site_scans, site_counts.idxmax()
    )
    scans["strata"] = scans.volume_bin.astype(str) + "_" + site
    return scans.reset_index()
