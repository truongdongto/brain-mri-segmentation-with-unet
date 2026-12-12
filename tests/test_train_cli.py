from pathlib import Path

import pandas as pd
import pytest

from brainseg.train import main

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY_MODEL = ["model.base_channels=4", "model.depth=2", "train.batch_size=4", "device=cpu"]


def _synthetic(lgg_dir: Path, tmp_path: Path) -> list[str]:
    """Overrides pointing the default config at the synthetic data and temporary files."""
    return [
        f"paths.data_dir={lgg_dir}",
        f"paths.split_file={tmp_path / 'splits.csv'}",
        f"paths.scan_stats_file={tmp_path / 'scan_stats.csv'}",
        f"paths.output_dir={tmp_path / 'outputs'}",
        "data.num_workers=0",
        "data.stratify=none",
        "data.val_fraction=0.25",
        "data.test_fraction=0.25",
    ]


def test_dry_run_resolves_config_without_creating_outputs(tmp_path):
    main(
        [
            "--config",
            str(CONFIGS / "debug.yaml"),
            "--dry-run",
            f"paths.output_dir={tmp_path / 'outputs'}",
        ]
    )
    assert not (tmp_path / "outputs").exists()


def test_check_data_builds_the_pipeline(lgg_dir, tmp_path):
    config = str(CONFIGS / "default.yaml")
    main(["--config", config, "--check-data", *_synthetic(lgg_dir, tmp_path), "train.batch_size=4"])
    assert (tmp_path / "splits.csv").exists()
    assert (tmp_path / "scan_stats.csv").exists()


def test_training_writes_a_complete_run_that_can_be_resumed(lgg_dir, tmp_path):
    config = str(CONFIGS / "default.yaml")
    summary = main(
        ["--config", config, *_synthetic(lgg_dir, tmp_path), *TINY_MODEL, "train.epochs=2"]
    )
    run_dir = Path(summary["run_dir"])
    files = ("config.yaml", "history.csv", "best.pt", "last.pt", "summary.json")
    for name in (*files, "val_patients.csv", "val_slices.csv"):
        assert (run_dir / name).exists(), name
    assert summary["epochs_run"] == 2
    assert 0.0 <= summary["best_val"]["dice_3d"] <= 1.0

    # The saved tables are those of the best epoch: they reproduce its stored metrics
    patients = pd.read_csv(run_dir / "val_patients.csv", index_col="patient_id")
    slices = pd.read_csv(run_dir / "val_slices.csv")
    assert patients.dice.mean() == pytest.approx(summary["best_val"]["dice_3d"])
    assert len(slices) == patients.n_slices.sum()
    assert {"tp", "fp", "fn", "target_px", "pred_px", "dice"} <= set(slices.columns)

    resumed = main(["--resume", str(run_dir), "train.epochs=3"])
    assert pd.read_csv(run_dir / "history.csv").epoch.tolist() == [1, 2, 3]
    assert resumed["epochs_run"] == 3


def test_overfit_batch_mode(lgg_dir, tmp_path):
    config = str(CONFIGS / "default.yaml")
    args = ["--config", config, "--overfit-batch", "5", *_synthetic(lgg_dir, tmp_path)]
    history = main([*args, *TINY_MODEL])
    assert [row["step"] for row in history] == [1, 2, 3, 4, 5]


def test_phase5_model_and_input_train_end_to_end(lgg_dir, tmp_path):
    pytest.importorskip("segmentation_models_pytorch")
    summary = main(
        [
            "--config",
            str(CONFIGS / "experiments/pretrained-r34.yaml"),
            *_synthetic(lgg_dir, tmp_path),
            "model.encoder=resnet18",
            "model.encoder_weights=null",  # no download in tests
            "data.input_mode=flair_25d",
            "train.epochs=1",
            "train.batch_size=4",
            "device=cpu",
        ]
    )
    assert summary["epochs_run"] == 1
    assert 0.0 <= summary["best_val"]["dice_3d"] <= 1.0
