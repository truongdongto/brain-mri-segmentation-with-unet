"""Tests for brainseg.evaluate: prediction, cache, TTA, scoring, ensemble and the CLI."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from brainseg.evaluate import (
    Prediction,
    ensemble,
    evaluate_runs,
    main,
    predict_probabilities,
    predict_run,
    score,
)
from brainseg.train import main as train_main

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def runs(lgg_dir, tmp_path_factory) -> list[Path]:
    """Two tiny runs (seeds 1 and 2) trained for one epoch on the synthetic data."""
    tmp = tmp_path_factory.mktemp("eval_runs")
    common = [
        "--config",
        str(CONFIGS / "default.yaml"),
        f"paths.data_dir={lgg_dir}",
        f"paths.split_file={tmp / 'splits.csv'}",
        f"paths.scan_stats_file={tmp / 'scan_stats.csv'}",
        f"paths.output_dir={tmp / 'outputs'}",
        "data.num_workers=0",
        "data.stratify=none",
        "data.val_fraction=0.25",
        "data.test_fraction=0.25",
        "model.base_channels=4",
        "model.depth=2",
        "train.batch_size=4",
        "train.epochs=1",
        "device=cpu",
    ]
    # Distinct names, as on Kaggle: run folders are <timestamp>_<name>, and two tiny runs can
    # finish within the same second
    return [
        Path(train_main([*common, f"seed={seed}", f"experiment_name=tiny-s{seed}"])["run_dir"])
        for seed in (1, 2)
    ]


def test_predict_run_shapes_and_cache(runs):
    first = predict_run(runs[0], "val")
    n = len(first.slices)
    assert first.probs.shape == first.masks.shape == (n, 32, 32)
    assert first.probs.dtype == np.float16 and first.masks.dtype == bool
    assert first.probs.min() >= 0.0 and first.probs.max() <= 1.0
    assert list(first.slices.columns) == ["patient_id", "slice_idx"]
    assert first.masks.any()  # validation contains tumour slices

    assert (runs[0] / "probs_val.npz").exists()
    cached = predict_run(runs[0], "val")
    fresh = predict_run(runs[0], "val", cache=False)
    for other in (cached, fresh):
        np.testing.assert_array_equal(other.probs, first.probs)
        np.testing.assert_array_equal(other.masks, first.masks)
        pd.testing.assert_frame_equal(other.slices, first.slices)


def test_test_split_and_tta_are_cached_separately(runs):
    test = predict_run(runs[0], "test", tta=True)
    assert (runs[0] / "probs_test_tta.npz").exists()
    assert set(test.slices.patient_id).isdisjoint(predict_run(runs[0], "val").slices.patient_id)
    with pytest.raises(ValueError, match="Unknown split"):
        predict_run(runs[0], "train")


class _Ramp(nn.Module):
    """Logits = first channel + a ramp along the width: not flip-equivariant."""

    def forward(self, x):
        return x[:, :1] + torch.linspace(-2, 2, x.shape[-1])


class _Identity(nn.Module):
    def forward(self, x):
        return x[:, :1]


def _loader():
    generator = torch.Generator().manual_seed(0)
    image = torch.randn(3, 3, 8, 8, generator=generator)
    return [{"image": image, "mask": torch.zeros(3, 1, 8, 8)}], image


def test_tta_averages_with_the_flipped_back_prediction():
    loader, image = _loader()
    probs, _ = predict_probabilities(_Ramp(), loader, tta=True)
    ramp = torch.linspace(-2, 2, 8)
    plain = torch.sigmoid(image[:, 0] + ramp)
    flipped = torch.sigmoid(image.flip(-1)[:, 0] + ramp).flip(-1)
    np.testing.assert_allclose(probs, ((plain + flipped) / 2).numpy(), atol=1e-3)

    # A flip-equivariant model gives the same answer with and without TTA
    with_tta, _ = predict_probabilities(_Identity(), loader, tta=True)
    without, _ = predict_probabilities(_Identity(), loader, tta=False)
    np.testing.assert_allclose(with_tta, without, atol=1e-3)


def _prediction() -> Prediction:
    """Two patients x 4 slices of 16 x 16; tumour on slices 2-3 of each; perfect probabilities."""
    masks = np.zeros((8, 16, 16), dtype=bool)
    masks[[1, 2, 5, 6], 4:10, 4:10] = True
    slices = pd.DataFrame({"patient_id": ["A"] * 4 + ["B"] * 4, "slice_idx": [1, 2, 3, 4] * 2})
    return Prediction(masks.astype(np.float16), masks, slices)


def test_score_applies_threshold_and_postprocessing():
    perfect = _prediction()
    assert score(perfect).compute()["dice_3d"] == pytest.approx(1.0)

    noisy = _prediction()
    noisy.probs[3, 0:2, 0:2] = 0.9  # a 4-voxel false alarm on an empty slice of patient A
    noisy.probs[1, 4:10, 4:10] = 0.4  # below the threshold: part of A's tumour is missed
    assert score(noisy).compute()["empty_fp_rate"] > 0
    for method, min_size in [("largest_component", 250), ("min_size", 10)]:
        metrics = score(noisy, method=method, min_size=min_size).compute()
        assert metrics["empty_fp_rate"] == 0
    assert score(noisy, method="min_size", min_size=1).compute()["empty_fp_rate"] > 0
    assert (
        score(noisy, threshold=0.3).compute()["dice_tumour_slices"]
        > (score(noisy).compute()["dice_tumour_slices"])
    )


def test_ensemble_averages_probabilities_of_the_same_slices():
    a, b = _prediction(), _prediction()
    b.probs[:] = 0
    mean = ensemble([a, b])
    np.testing.assert_allclose(mean.probs, a.probs.astype(np.float32) / 2, atol=1e-3)
    shuffled = Prediction(b.probs, b.masks, b.slices.iloc[::-1].reset_index(drop=True))
    with pytest.raises(ValueError, match="same slices"):
        ensemble([a, shuffled])


def test_evaluate_runs_scores_each_run_and_the_ensemble(runs):
    evaluation = evaluate_runs(runs, "val", with_ensemble=True)
    assert list(evaluation.metrics.index) == [run.name for run in runs] + ["ensemble"]
    assert evaluation.metrics.dice_3d.between(0, 1).all()


def test_cli_writes_metrics_tables_and_settings(runs, tmp_path):
    out = tmp_path / "eval"
    args = [*map(str, runs), "--split", "val", "--ensemble", "--run-paths"]
    main([*args, "--postprocess", "min_size", "--min-size", "5", "--output-dir", str(out)])
    metrics = pd.read_csv(out / "metrics.csv", index_col="run")
    assert list(metrics.index) == [run.name for run in runs] + ["ensemble", "mean", "std"]
    assert metrics.loc["mean", "dice_3d"] == pytest.approx(metrics.dice_3d.iloc[:2].mean())
    for name in [run.name for run in runs] + ["ensemble"]:
        assert (out / f"{name}_patients.csv").exists() and (out / f"{name}_slices.csv").exists()
    settings = json.loads((out / "settings.json").read_text())
    assert settings["settings"] == {
        "tta": False,
        "threshold": 0.5,
        "postprocess": "min_size",
        "min_size": 5,
    }
    assert settings["split"] == "val" and settings["ensemble"] is True
