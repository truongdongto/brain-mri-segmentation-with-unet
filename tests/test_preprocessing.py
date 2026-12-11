import numpy as np
import pytest

from brainseg.data import preprocessing
from brainseg.data.index import read_image
from brainseg.data.preprocessing import (
    compute_scan_stats,
    get_scan_stats,
    head_region,
    load_or_compute_scan_stats,
    normalize_image,
)


def test_head_region_fills_holes_and_skips_background():
    image = np.full((20, 20, 3), 3, np.uint8)  # background noise below the threshold
    image[4:16, 4:16] = 100  # head
    image[8:12, 8:12] = 0  # dark hole inside the head (e.g. CSF in FLAIR)
    head = head_region(image)
    assert head[4:16, 4:16].all()
    assert head.sum() == 12 * 12


def test_scan_stats_pool_head_pixels_over_all_slices(lgg_index):
    scan_id = lgg_index.scan_id.iloc[0]
    stats = compute_scan_stats(lgg_index[lgg_index.scan_id == scan_id])
    pixels = []
    for path in lgg_index.image_path[lgg_index.scan_id == scan_id]:
        image = read_image(path)
        pixels.append(image[head_region(image)].astype(float))
    pixels = np.concatenate(pixels)
    mean, std = get_scan_stats(stats, scan_id)
    np.testing.assert_allclose(mean, pixels.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(std, pixels.std(axis=0), rtol=1e-5)
    assert mean.dtype == np.float32 and mean.shape == (3,)


def test_normalize_image_z_scores_and_clips():
    image = np.zeros((2, 2, 3), np.uint8)
    image[0, 0] = [10, 20, 30]
    out = normalize_image(image, mean=[0, 0, 0], std=[10, 10, 10], clip=None)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0, 0], [1, 2, 3])
    clipped = normalize_image(image, mean=[0, 0, 0], std=[1, 1, 1], clip=5.0)
    assert clipped.max() == 5.0
    assert np.isfinite(normalize_image(image, [0, 0, 0], [0, 0, 0])).all()  # std 0 is safe


def test_scan_stats_cache_is_reused_and_refreshed(lgg_index, tmp_path, monkeypatch):
    path = tmp_path / "stats.csv"
    first = load_or_compute_scan_stats(lgg_index, path)
    assert path.exists()

    def fail(*args, **kwargs):
        raise AssertionError("should have used the cache")

    monkeypatch.setattr(preprocessing, "compute_scan_stats", fail)
    cached = load_or_compute_scan_stats(lgg_index, path)
    np.testing.assert_allclose(cached.mean_1, first.mean_1)
    with pytest.raises(AssertionError, match="cache"):  # other threshold -> recompute
        load_or_compute_scan_stats(lgg_index, path, threshold=20)
