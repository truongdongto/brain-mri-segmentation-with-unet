from pathlib import Path

from brainseg.train import main

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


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
    main(
        [
            "--config",
            str(CONFIGS / "default.yaml"),
            "--check-data",
            f"paths.data_dir={lgg_dir}",
            f"paths.split_file={tmp_path / 'splits.csv'}",
            f"paths.scan_stats_file={tmp_path / 'scan_stats.csv'}",
            "data.num_workers=0",
            "data.stratify=none",
            "data.val_fraction=0.25",
            "data.test_fraction=0.25",
            "train.batch_size=4",
        ]
    )
    assert (tmp_path / "splits.csv").exists()
    assert (tmp_path / "scan_stats.csv").exists()
