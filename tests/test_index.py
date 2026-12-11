from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from brainseg.data.index import build_slice_index, patient_id_from_scan, read_image, scan_summary

SCAN = "TCGA_CS_4941_19960909"
SCAN_NO_MASK = "TCGA_HT_A61A_20000127"


def _write_slice(scan_dir: Path, idx: int, tumor_pixels: int | None) -> None:
    """Write a 3-channel slice and, unless `tumor_pixels` is None, its 0/255 mask."""
    scan_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(scan_dir / f"{scan_dir.name}_{idx}.tif", np.zeros((8, 8, 3), np.uint8))
    if tumor_pixels is not None:
        mask = np.zeros((8, 8), np.uint8)
        mask.flat[:tumor_pixels] = 255
        tifffile.imwrite(scan_dir / f"{scan_dir.name}_{idx}_mask.tif", mask)


@pytest.fixture
def data_dir(tmp_path):
    for idx, tumor_pixels in [(1, 0), (2, 3), (10, 5)]:
        _write_slice(tmp_path / SCAN, idx, tumor_pixels)
    _write_slice(tmp_path / SCAN_NO_MASK, 1, None)
    (tmp_path / "data.csv").write_text("Patient\nTCGA_CS_4941\n")
    return tmp_path


def test_patient_id_from_scan():
    assert patient_id_from_scan(SCAN) == "TCGA_CS_4941"
    assert patient_id_from_scan(SCAN_NO_MASK) == "TCGA_HT_A61A"
    with pytest.raises(ValueError):
        patient_id_from_scan("not_a_scan_folder")


def test_slices_are_sorted_numerically(data_dir):
    index = build_slice_index(data_dir)
    assert index[index.scan_id == SCAN].slice_idx.tolist() == [1, 2, 10]


def test_files_outside_scan_folders_are_ignored(data_dir):
    index = build_slice_index(data_dir)
    assert len(index) == 4
    assert set(index.patient_id) == {"TCGA_CS_4941", "TCGA_HT_A61A"}


def test_mask_stats(data_dir):
    index = build_slice_index(data_dir).set_index(["scan_id", "slice_idx"])
    assert index.loc[(SCAN, 1), "tumor_area"] == 0
    assert index.loc[(SCAN, 10), "tumor_area"] == 5
    assert index.loc[(SCAN, 2), "has_tumor"]
    assert not index.loc[(SCAN, 1), "has_tumor"]


def test_missing_mask_is_reported(data_dir):
    row = build_slice_index(data_dir).query("scan_id == @SCAN_NO_MASK").iloc[0]
    assert row.mask_path is None
    assert pd.isna(row.tumor_area)
    assert not row.has_tumor


def test_scan_summary(lgg_index):
    scans = scan_summary(lgg_index)
    assert len(scans) == 12
    assert (scans.n_slices == 8).all() and (scans.n_tumor_slices == 4).all()
    assert set(scans.institution) == {"CS", "DU", "FG", "HT"}
    assert scans.volume_bin.value_counts().tolist() == [4, 4, 4]
    small = scans.tumor_volume[scans.volume_bin == "small"].max()
    assert small <= scans.tumor_volume[scans.volume_bin == "large"].min()


def test_scan_summary_strata_merge_small_sites(lgg_index):
    per_site = scan_summary(lgg_index, min_site_scans=1)  # every site big enough
    expected = per_site.volume_bin.astype(str) + "_" + per_site.institution
    assert per_site.strata.equals(expected)
    merged = scan_summary(lgg_index)  # 3 scans per site < 5: all join one site
    assert merged.strata.nunique() == 3


def test_read_image_keeps_stored_values(data_dir):
    mask = read_image(data_dir / SCAN / f"{SCAN}_2_mask.tif")
    assert mask.shape == (8, 8)
    assert set(np.unique(mask).tolist()) == {0, 255}
