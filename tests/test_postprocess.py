"""Tests for 3D post-processing of predicted masks."""

import numpy as np
import pandas as pd
import pytest

from brainseg.postprocess import component_sizes, postprocess_slices, postprocess_volume


def _volume() -> np.ndarray:
    """A lesion of 3 x 4 x 4 = 48 voxels on slices 1-3, and a 2-voxel false alarm on slice 6."""
    volume = np.zeros((8, 16, 16), dtype=bool)
    volume[1:4, 4:8, 4:8] = True
    volume[6, 12, 12:14] = True
    return volume


def test_none_returns_an_unchanged_copy():
    volume = _volume()
    out = postprocess_volume(volume, "none")
    np.testing.assert_array_equal(out, volume)
    assert out is not volume


def test_largest_component_keeps_only_the_lesion():
    out = postprocess_volume(_volume(), "largest_component")
    assert out.sum() == 48 and out[1:4, 4:8, 4:8].all()


def test_min_size_counts_voxels_across_slices():
    volume = np.zeros((6, 16, 16), dtype=bool)
    volume[1:4, 2:4, 2:4] = True  # 4 voxels per slice, 12 in 3D
    volume[5, 10, 10] = True  # 1 voxel
    out = postprocess_volume(volume, "min_size", min_size=10)
    assert out.sum() == 12  # kept although no single slice reaches 10 voxels
    assert postprocess_volume(volume, "min_size", min_size=13).sum() == 0
    assert postprocess_volume(volume, "min_size", min_size=1).sum() == 13


def test_components_connect_diagonally_between_slices():
    volume = np.zeros((2, 8, 8), dtype=bool)
    volume[0, 2, 2] = True
    volume[1, 3, 3] = True  # shifted one pixel in both directions on the next slice
    assert sorted(component_sizes(volume)) == [2]
    assert postprocess_volume(volume, "largest_component").sum() == 2


def test_empty_volume_stays_empty():
    empty = np.zeros((4, 8, 8), dtype=bool)
    for method in ("none", "largest_component", "min_size"):
        assert not postprocess_volume(empty, method).any()


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="Unknown post-processing"):
        postprocess_volume(_volume(), "biggest")


def _patients():
    """Patient A: the volume from `_volume`. Patient B: a 4-voxel blob where A's false alarm
    sits. Rows are shuffled, as slice tables need not be in slice order."""
    a = _volume()
    b = np.zeros((3, 16, 16), dtype=bool)
    b[1, 12:14, 12:14] = True
    masks = np.concatenate([a, b])
    slices = pd.DataFrame(
        {"patient_id": ["A"] * len(a) + ["B"] * len(b), "slice_idx": [*range(1, 9), 1, 2, 3]}
    )
    order = np.random.default_rng(0).permutation(len(masks))
    return masks[order], slices.iloc[order].reset_index(drop=True)


def test_slices_are_processed_per_patient_and_returned_in_their_rows():
    masks, slices = _patients()
    out = postprocess_slices(masks, slices, "largest_component")
    a = (slices.patient_id == "A").to_numpy()
    assert out[a].sum() == 48  # A loses its false alarm
    assert out[~a].sum() == 4  # B's blob is B's largest component, not merged with A
    lesion_rows = a & slices.slice_idx.between(2, 4).to_numpy()
    assert out[lesion_rows].any(axis=(1, 2)).all()  # rows still hold their own slice


def test_none_on_slices_and_input_checks():
    masks, slices = _patients()
    np.testing.assert_array_equal(postprocess_slices(masks, slices, "none"), masks)
    with pytest.raises(ValueError, match="masks but"):
        postprocess_slices(masks[:-1], slices, "min_size")
    duplicated = slices.copy()
    duplicated.loc[duplicated.patient_id == "B", "slice_idx"] = 1
    with pytest.raises(ValueError, match="same slice index"):
        postprocess_slices(masks, duplicated, "min_size")
