"""Tests for tumour shape features."""

import numpy as np
import pandas as pd
import pytest

from brainseg.data.index import scan_summary
from brainseg.features import FEATURES, features_table, ground_truth_features, shape_features

YY, XX = np.mgrid[:96, :96]
DISC = ((YY - 48) ** 2 + (XX - 48) ** 2) <= 20**2
ELLIPSE = ((YY - 48) / 15) ** 2 + ((XX - 48) / 30) ** 2 <= 1
L_SHAPE = np.zeros((96, 96), dtype=bool)
L_SHAPE[20:70, 20:35] = True
L_SHAPE[55:70, 20:70] = True


def test_shape_ratios_rank_simple_shapes():
    disc, ellipse, l_shape = (shape_features(m[None]) for m in (DISC, ELLIPSE, L_SHAPE))
    assert disc["eccentricity"] < 0.05
    assert ellipse["eccentricity"] == pytest.approx(np.sqrt(1 - (15 / 30) ** 2), abs=0.01)
    assert disc["solidity"] > 0.95 and l_shape["solidity"] < 0.75
    assert 0.85 < disc["circularity"] <= 1.05
    assert disc["circularity"] > ellipse["circularity"] > l_shape["circularity"]


def test_sizes_count_voxels_slices_and_components():
    volume = np.zeros((6, 96, 96), dtype=bool)
    volume[1:4] = DISC  # one lesion on slices 1-3
    volume[5, 0:3, 0:3] = True  # a separate 9-voxel component
    features = shape_features(volume)
    assert features["volume"] == 3 * DISC.sum() + 9
    assert features["n_slices"] == 4
    assert features["max_area"] == DISC.sum()
    assert features["n_components"] == 2
    # Shape ratios come from the largest component of the largest slice (the disc)
    assert features["eccentricity"] < 0.05


def test_rectangle_fills_its_bounding_box():
    square = np.zeros((1, 32, 32), dtype=bool)
    square[0, 8:20, 4:28] = True
    features = shape_features(square)
    assert features["extent"] == pytest.approx(1.0)
    assert features["solidity"] == pytest.approx(1.0)


def test_empty_volume_has_zero_sizes_and_no_shape():
    features = shape_features(np.zeros((3, 16, 16), dtype=bool))
    assert (features["volume"], features["n_slices"], features["n_components"]) == (0, 0, 0)
    assert np.isnan([features[k] for k in ("solidity", "eccentricity", "circularity")]).all()
    with pytest.raises(ValueError, match="volume"):
        shape_features(np.zeros((16, 16), dtype=bool))


def test_features_table_groups_rows_by_patient():
    masks = np.stack([DISC, DISC, ELLIPSE, np.zeros_like(DISC)])
    slices = pd.DataFrame({"patient_id": ["B", "A", "B", "A"], "slice_idx": [2, 1, 1, 2]})
    table = features_table(masks, slices)
    assert list(table.index) == ["A", "B"] and list(table.columns) == list(FEATURES)
    assert table.loc["A", "volume"] == DISC.sum() and table.loc["A", "n_slices"] == 1
    assert table.loc["B", "volume"] == DISC.sum() + ELLIPSE.sum()
    assert table.loc["B", "max_area"] == ELLIPSE.sum()  # slice 1 of B holds the ellipse
    with pytest.raises(ValueError, match="masks but"):
        features_table(masks[:3], slices)


def test_ground_truth_features_match_the_slice_index(lgg_index):
    patients = sorted(lgg_index.patient_id.unique())[:4]
    table = ground_truth_features(lgg_index, patients)
    scans = scan_summary(lgg_index).set_index("patient_id").loc[patients]
    assert list(table.index) == patients
    assert (table.volume == scans.tumor_volume).all()
    assert (table.n_slices == 4).all() and (table.n_components == 1).all()  # synthetic squares
    assert np.allclose(table.extent, 1.0) and np.allclose(table.solidity, 1.0)
