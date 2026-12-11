"""Optional experiment tracking, selected by `cfg.logging.tracker` (none | wandb).

`history.csv` in the run directory is always written; a tracker only mirrors it online.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


class NullTracker:
    def log(self, metrics: dict, step: int) -> None:
        pass

    def finish(self) -> None:
        pass


class WandbTracker:
    def __init__(self, cfg: DictConfig, run_dir: Path) -> None:
        try:
            import wandb
        except ImportError as error:
            raise ImportError(
                "logging.tracker=wandb needs wandb: pip install -e '.[experiments]'"
            ) from error
        self.run = wandb.init(
            project=cfg.logging.project,
            name=run_dir.name,
            config=OmegaConf.to_container(cfg, resolve=True),
            dir=str(run_dir),
        )

    def log(self, metrics: dict, step: int) -> None:
        self.run.log(metrics, step=step)

    def finish(self) -> None:
        self.run.finish()


def make_tracker(cfg: DictConfig, run_dir: Path) -> NullTracker | WandbTracker:
    if cfg.logging.tracker == "none":
        return NullTracker()
    if cfg.logging.tracker == "wandb":
        return WandbTracker(cfg, run_dir)
    raise ValueError(f"Unknown tracker {cfg.logging.tracker!r}: use none or wandb")
