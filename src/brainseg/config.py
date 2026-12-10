"""Config loading: YAML files with single inheritance plus CLI overrides.

An experiment config can start with `base: default.yaml` and list only what
changes. The merged config is in struct mode: an unknown key (a typo such as
`train.learning_rate`) raises an error instead of being silently added.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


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
