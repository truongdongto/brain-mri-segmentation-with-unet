"""Tests for the patient split."""

import numpy as np
import pandas as pd
import pytest

from brainseg.data.index import scan_summary
from brainseg.data.split import (
    SPLITS,
    load_or_create_split,
    make_patient_split,
    subset_split,
    summarize_split,
    validate_split,
)

SITE_COUNTS = {"DU": 45, "HT": 34, "CS": 16, "FG": 14, "EZ": 1}  # as in the real data


@pytest.fixture(scope="module")
def scans() -> pd.DataFrame:
    """110 fake patients with realistic slice counts, tumour sizes and institutions."""
    rng = np.random.default_rng(0)
    sites = rng.permutation([s for s, n in SITE_COUNTS.items() for _ in range(n)])
    rows = []
    for i, site in enumerate(sites):
        patient = f"TCGA_{site}_{i:04d}"
        n_slices = int(rng.integers(20, 89))
        first = n_slices // 3
        tumour = range(first, first + max(3, n_slices // 3))
        area = int(rng.lognormal(7, 0.9))
        for s in range(1, n_slices + 1):
            rows.append(
                {
                    "patient_id": patient,
                    "scan_id": f"{patient}_20000101",
                    "slice_idx": s,
                    "tumor_area": area if s in tumour else 0,
                    "has_tumor": s in tumour,
                }
            )
    return scan_summary(pd.DataFrame(rows))


def _manual_split(scans: pd.DataFrame) -> pd.DataFrame:
    pattern = np.array(["train"] * 8 + ["val", "test"])
    return pd.DataFrame({"patient_id": scans.patient_id, "split": np.resize(pattern, len(scans))})


def test_every_patient_gets_exactly_one_split(scans):
    split = make_patient_split(scans, 0.15, 0.15, seed=42)
    assert {"patient_id", "split"} <= set(split.columns)
    validate_split(split, scans)


def test_split_sizes_follow_the_fractions(scans):
    counts = make_patient_split(scans, 0.15, 0.15, seed=42).split.value_counts()
    assert abs(counts["test"] - 0.15 * 110) <= 1
    assert abs(counts["val"] - 0.15 * 110) <= 1
    assert counts.sum() == 110


def test_same_seed_gives_same_split(scans):
    def run(seed):
        split = make_patient_split(scans, 0.15, 0.15, seed=seed)
        return split[["patient_id", "split"]].sort_values("patient_id", ignore_index=True)

    pd.testing.assert_frame_equal(run(1), run(1))
    assert not run(1).split.equals(run(2).split)


def test_volume_bins_are_balanced_in_every_split(scans):
    split = make_patient_split(scans, 0.15, 0.15, seed=42, stratify="volume_bin")
    merged = scans.merge(split, on="patient_id")
    table = pd.crosstab(merged.split, merged.volume_bin)
    for name, row in table.iterrows():
        expected = row.sum() / len(row)
        assert (row - expected).abs().max() <= 1.5, f"{name} is not stratified:\n{table}"


def test_strata_keep_every_large_site_in_every_split(scans):
    split = make_patient_split(scans, 0.15, 0.15, seed=42, stratify="strata")
    merged = scans.merge(split, on="patient_id")
    table = pd.crosstab(merged.split, merged.institution)
    assert (table[["DU", "HT", "CS", "FG"]] > 0).all().all(), f"a site is missing:\n{table}"


def test_works_without_stratification(scans):
    validate_split(make_patient_split(scans, 0.2, 0.1, seed=0, stratify=None), scans)


def test_load_or_create_split_saves_a_new_split(scans, tmp_path):
    path = tmp_path / "splits.csv"
    split = load_or_create_split(path, scans, 0.15, 0.15, seed=42)
    assert path.exists()
    pd.testing.assert_frame_equal(pd.read_csv(path), split)


def test_load_or_create_split_reuses_the_saved_file(scans, tmp_path):
    path = tmp_path / "splits.csv"
    saved = _manual_split(scans)
    saved.to_csv(path, index=False)
    loaded = load_or_create_split(path, scans, 0.15, 0.15, seed=42)
    pd.testing.assert_frame_equal(loaded, saved)


def test_validate_split_rejects_bad_splits(scans):
    good = _manual_split(scans)
    validate_split(good, scans)
    with pytest.raises(ValueError, match="more than one row"):
        validate_split(pd.concat([good, good.head(1).assign(split="test")]), scans)
    with pytest.raises(ValueError, match="without a split"):
        validate_split(good.iloc[1:], scans)
    with pytest.raises(ValueError, match="unknown split names"):
        validate_split(good.assign(split="holdout"), scans)


def test_subset_split_keeps_every_split(scans):
    small = subset_split(_manual_split(scans), max_patients=10, seed=0)
    assert set(small.split) == set(SPLITS)
    assert 9 <= len(small) <= 12
    assert subset_split(_manual_split(scans), None, seed=0).shape[0] == len(scans)


def test_summarize_split_counts_patients_bins_and_sites(scans):
    summary = summarize_split(_manual_split(scans), scans)
    assert list(summary.index) == list(SPLITS)
    assert summary.patients.sum() == len(scans)
    assert {"small", "medium", "large", "DU", "HT"} <= set(summary.columns)
    assert summary[["small", "medium", "large"]].sum().sum() == len(scans)
