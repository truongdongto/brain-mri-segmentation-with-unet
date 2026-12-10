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
