from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from brainseg.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_default_config_has_core_sections():
    cfg = load_config(CONFIGS / "default.yaml")
    for section in ("paths", "data", "model", "train", "logging"):
        assert section in cfg


def test_child_config_inherits_and_overrides():
    base = load_config(CONFIGS / "default.yaml")
    debug = load_config(CONFIGS / "debug.yaml")
    assert debug.train.epochs == 2
    assert debug.train.lr == base.train.lr
    assert "base" not in debug


def test_cli_overrides_are_typed():
    cfg = load_config(CONFIGS / "default.yaml", ["train.lr=3e-4", "train.epochs=5"])
    assert cfg.train.lr == pytest.approx(3e-4)
    assert cfg.train.epochs == 5


def test_unknown_override_key_raises():
    with pytest.raises(ConfigKeyError):
        load_config(CONFIGS / "default.yaml", ["train.learning_rate=1e-3"])


def test_unknown_key_in_child_config_raises(tmp_path):
    (tmp_path / "default.yaml").write_text((CONFIGS / "default.yaml").read_text())
    (tmp_path / "typo.yaml").write_text("base: default.yaml\ntrain:\n  epoch: 3\n")
    with pytest.raises(ConfigKeyError):
        load_config(tmp_path / "typo.yaml")


@pytest.mark.parametrize(
    "path", sorted(CONFIGS.glob("**/*.yaml")), ids=lambda p: str(p.relative_to(CONFIGS))
)
def test_every_config_loads(path):
    load_config(path)


EXPERIMENTS = sorted((CONFIGS / "experiments").glob("*.yaml"))


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_experiment_name_matches_file_name(path):
    # kaggle_experiments.ipynb finds runs by the file name
    assert load_config(path).experiment_name == path.stem


def test_baseline_experiment_is_the_default_config():
    baseline = load_config(CONFIGS / "experiments/baseline.yaml", ["experiment_name=x"])
    default = load_config(CONFIGS / "default.yaml", ["experiment_name=x"])
    assert OmegaConf.to_container(baseline) == OmegaConf.to_container(default)
