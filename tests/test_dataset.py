"""Tests for BrainMRIDataset."""

import albumentations as A
import numpy as np
import pytest
import torch

from brainseg.data.dataset import FLAIR, BrainMRIDataset, neighbour_paths
from brainseg.data.index import read_image
from brainseg.data.preprocessing import compute_scan_stats, get_scan_stats, head_region


@pytest.fixture(scope="module")
def stats(lgg_index):
    return compute_scan_stats(lgg_index)


@pytest.fixture(scope="module")
def patients(lgg_index):
    return sorted(lgg_index.patient_id.unique())[:3]


def test_keeps_only_the_given_patients(lgg_index, stats, patients):
    ds = BrainMRIDataset(lgg_index, patients, stats)
    assert len(ds) == lgg_index.patient_id.isin(patients).sum()
    assert set(ds.slices.patient_id) == set(patients)
    assert list(ds.slices.index) == list(range(len(ds)))


def test_item_format(lgg_index, stats, patients):
    item = BrainMRIDataset(lgg_index, patients, stats)[0]
    image, mask = item["image"], item["mask"]
    assert isinstance(image, torch.Tensor) and image.dtype == torch.float32
    assert image.shape == (3, 32, 32)
    assert isinstance(mask, torch.Tensor) and mask.dtype == torch.float32
    assert mask.shape == (1, 32, 32)
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    assert item["patient_id"] in patients
    assert {"scan_id", "slice_idx"} <= set(item)


def test_items_follow_the_slices_table(lgg_index, stats, patients):
    ds = BrainMRIDataset(lgg_index, patients, stats)
    for i in (0, len(ds) // 2, len(ds) - 1):
        row, item = ds.slices.iloc[i], ds[i]
        assert item["scan_id"] == row.scan_id
        assert int(item["slice_idx"]) == row.slice_idx
        assert item["mask"].sum().item() == row.tumor_area  # mask converted to {0, 1}


def test_each_scan_is_z_scored_with_its_own_stats(lgg_index, stats, patients):
    ds = BrainMRIDataset(lgg_index, patients[:1], stats, transform=None, clip=None)
    values = []
    for i in range(len(ds)):
        head = head_region(read_image(ds.slices.image_path.iloc[i]))
        values.append(ds[i]["image"].numpy()[:, head])
    values = np.concatenate(values, axis=1)
    np.testing.assert_allclose(values.mean(axis=1), 0, atol=1e-3)
    np.testing.assert_allclose(values.std(axis=1), 1, atol=1e-3)


def test_transform_is_applied_to_image_and_mask(lgg_index, stats, patients):
    plain = BrainMRIDataset(lgg_index, patients[:1], stats)
    flip = A.Compose([A.HorizontalFlip(p=1.0)])
    flipped = BrainMRIDataset(lgg_index, patients[:1], stats, transform=flip)
    i = int(np.flatnonzero(plain.slices.has_tumor.to_numpy(bool))[0])
    torch.testing.assert_close(flipped[i]["image"], plain[i]["image"].flip(-1))
    torch.testing.assert_close(flipped[i]["mask"], plain[i]["mask"].flip(-1))


def test_flair_25d_stacks_the_neighbouring_flair_slices(lgg_index, stats, patients):
    ds = BrainMRIDataset(lgg_index, patients[:1], stats, clip=None, input_mode="flair_25d")
    order = ds.slices.sort_values("slice_idx")
    mean, std = get_scan_stats(stats, order.scan_id.iloc[0])
    flair = {
        row.slice_idx: (read_image(row.image_path)[..., FLAIR] - mean[FLAIR]) / std[FLAIR]
        for row in order.itertuples()
    }
    first, last = order.slice_idx.min(), order.slice_idx.max()
    for i, idx in zip(order.index, order.slice_idx, strict=True):
        image = ds[i]["image"].numpy()
        expected = [flair[max(idx - 1, first)], flair[idx], flair[min(idx + 1, last)]]
        np.testing.assert_allclose(image, np.stack(expected), rtol=1e-5, atol=1e-4)


def test_flair_25d_uses_the_slice_itself_across_a_gap(lgg_index, stats, patients):
    scan = lgg_index[lgg_index.patient_id == patients[0]]
    gapped = lgg_index.drop(scan.index[scan.slice_idx == 4])  # slices 3 and 5 lose a neighbour
    neighbours = neighbour_paths(gapped[gapped.patient_id == patients[0]])
    by_idx = gapped[gapped.patient_id == patients[0]].set_index("slice_idx").image_path
    rows = neighbours.join(gapped.slice_idx).set_index("slice_idx")
    assert rows.above[3] == by_idx[3] and rows.below[5] == by_idx[5]
    assert rows.below[3] == by_idx[2] and rows.above[5] == by_idx[6]


def test_unknown_input_mode_is_rejected(lgg_index, stats, patients):
    with pytest.raises(ValueError, match="Unknown input mode"):
        BrainMRIDataset(lgg_index, patients, stats, input_mode="3d")
