"""Config loading: YAML files with single inheritance plus CLI overrides.

An experiment config can start with `base: default.yaml` and list only what
changes. The merged config is in struct mode: an unknown key (a typo such as
`train.learning_rate`) raises an error instead of being silently added.

A run folder keeps the full config it was trained with; `load_run_config` reloads it, filling in
keys that were added to default.yaml after the run, so older runs still load with newer code.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

# configs/default.yaml of the repository (the package is installed in editable mode)
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> DictConfig:
    """Load `path`, resolve its `base` chain, then apply `key=value` overrides."""
    path = Path(path)
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"{path} must contain a mapping at the top level")

    base = cfg.pop("base", None)
    if base is not None:
        cfg = OmegaConf.merge(load_config(path.parent / base), cfg)
    OmegaConf.set_struct(cfg, True)

    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def load_run_config(
    run_dir: str | Path, overrides: Sequence[str] = (), defaults: str | Path = DEFAULT_CONFIG
) -> DictConfig:
    """Load `run_dir/config.yaml` on top of `defaults`, then apply `key=value` overrides.

    The run's own values always win; `defaults` only supplies keys the run's config lacks,
    such as options added in a later phase (they keep their default behaviour).
    """
    cfg = OmegaConf.merge(load_config(defaults), OmegaConf.load(Path(run_dir) / "config.yaml"))
    OmegaConf.set_struct(cfg, True)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg
