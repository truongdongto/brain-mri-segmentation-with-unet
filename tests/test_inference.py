"""Tests for inference outside the training pipeline (the demo)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from brainseg.data.index import read_image
from brainseg.data.preprocessing import compute_scan_stats, image_stats, normalize_image
from brainseg.engine import save_checkpoint
from brainseg.inference import Segmenter, slice_number, split_scan_files, to_rgb
from brainseg.models import build_model


@pytest.fixture
def checkpoint(tmp_path, make_cfg) -> Path:
    """A tiny untrained U-Net saved like a run's best.pt, for 32 x 32 slices."""
    cfg = make_cfg("model.base_channels=4", "model.depth=2", "data.image_size=32")
    path = tmp_path / "best.pt"
    config = OmegaConf.to_container(cfg, resolve=True)
    save_checkpoint(path, build_model(cfg), epoch=1, metrics={"dice_3d": 0.5}, config=config)
    return path


@pytest.fixture
def scan(lgg_index) -> np.ndarray:
    first = lgg_index.scan_id.iloc[0]
    paths = lgg_index[lgg_index.scan_id == first].sort_values("slice_idx").image_path
    return np.stack([read_image(path) for path in paths])


def test_image_stats_match_the_training_statistics(lgg_index):
    first = lgg_index.scan_id.iloc[0]
    rows = lgg_index[lgg_index.scan_id == first]
    mean, std = image_stats(read_image(path) for path in rows.image_path)
    expected = compute_scan_stats(rows).iloc[0]
    np.testing.assert_allclose(mean, expected[["mean_0", "mean_1", "mean_2"]].to_numpy(float))
    np.testing.assert_allclose(std, expected[["std_0", "std_1", "std_2"]].to_numpy(float))


def test_to_rgb_handles_grey_alpha_and_16_bit():
    grey = np.arange(12, dtype=np.uint8).reshape(3, 4)
    np.testing.assert_array_equal(to_rgb(grey), np.repeat(grey[..., None], 3, axis=-1))
    rgba = np.zeros((3, 4, 4), dtype=np.uint8)
    assert to_rgb(rgba).shape == (3, 4, 3)
    wide = np.full((2, 2), 1000, dtype=np.uint16)
    assert to_rgb(wide).max() == 255 and to_rgb(wide).dtype == np.uint8
    with pytest.raises(ValueError, match="channels"):
        to_rgb(np.zeros((3, 4, 2)))


def test_scan_files_are_ordered_by_slice_number_and_paired_with_masks():
    names = ["P_10.tif", "P_2_mask.tif", "P_2.tif", "notes.png", "P_10_mask.tif", "P_1.tif"]
    images, masks = split_scan_files(names)
    assert [p.name for p in images] == ["P_1.tif", "P_2.tif", "P_10.tif", "notes.png"]
    assert {k: p.name for k, p in masks.items()} == {2: "P_2_mask.tif", 10: "P_10_mask.tif"}
    assert slice_number("x/P_10.tif") == 10 and slice_number("notes.png") is None


def test_predict_follows_the_training_preprocessing(checkpoint, scan):
    segmenter = Segmenter.from_checkpoint(checkpoint)
    probs = segmenter.predict(list(scan), batch_size=3)
    assert probs.shape == scan.shape[:3] and probs.dtype == np.float32

    mean, std = image_stats(scan)
    x = np.stack([normalize_image(image, mean, std, segmenter.cfg.data.clip) for image in scan])
    with torch.no_grad():
        logits = segmenter.model(torch.from_numpy(x.transpose(0, 3, 1, 2).copy()))
    np.testing.assert_allclose(probs, torch.sigmoid(logits)[:, 0].numpy(), atol=1e-5)
    assert segmenter.threshold == 0.5


def test_predict_resizes_and_accepts_grey_slices(checkpoint, scan):
    segmenter = Segmenter.from_checkpoint(checkpoint)
    bigger = np.stack([image.repeat(2, axis=0).repeat(2, axis=1) for image in scan])
    assert segmenter.predict(list(bigger)).shape == (len(scan), 64, 64)
    flair = scan[..., 1]
    assert segmenter.predict(list(flair)).shape == flair.shape
    with pytest.raises(ValueError, match="same size"):
        segmenter.predict([scan[0], bigger[0]])
    with pytest.raises(ValueError, match="No slices"):
        segmenter.predict([])


def test_only_single_slice_models_are_supported(tmp_path, make_cfg):
    cfg = make_cfg("model.base_channels=4", "model.depth=2", "data.input_mode=flair_25d")
    path = tmp_path / "best.pt"
    save_checkpoint(path, build_model(cfg), config=OmegaConf.to_container(cfg, resolve=True))
    with pytest.raises(ValueError, match="input_mode 2d"):
        Segmenter.from_checkpoint(path)
