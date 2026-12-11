"""Training entry point.

Usage:
    python -m brainseg.train --config configs/default.yaml
    python -m brainseg.train --config configs/debug.yaml train.lr=3e-4 train.epochs=5
    python -m brainseg.train --config configs/kaggle.yaml --dry-run      # check config only
    python -m brainseg.train --config configs/default.yaml --check-data  # build data, show a batch
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from omegaconf import DictConfig, OmegaConf

from brainseg.config import load_config
from brainseg.data.pipeline import build_data
from brainseg.data.split import summarize_split
from brainseg.utils import create_run_dir, get_device, seed_everything

log = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a brain MRI segmentation model.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve and print the config, then exit without touching the data",
    )
    mode.add_argument(
        "--check-data",
        action="store_true",
        help="build the data pipeline, print the split summary and one batch, then exit",
    )
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. train.lr=3e-4")
    return parser.parse_args(argv)


def check_data(cfg: DictConfig) -> None:
    """Build every split and log what a model would receive."""
    data = build_data(cfg)
    summary = summarize_split(data.split, data.scans)
    log.info("Patient split:\n%s", summary.to_string())
    log.info("Slices per split: %s", {name: len(ds) for name, ds in data.datasets.items()})
    batch = next(iter(data.loaders["train"]))
    image, mask = batch["image"], batch["mask"]
    log.info(
        "Train batch image: shape %s, %s, range [%.2f, %.2f], mean %.2f, std %.2f",
        tuple(image.shape),
        image.dtype,
        image.min(),
        image.max(),
        image.mean(),
        image.std(),
    )
    n_tumour = int((mask.flatten(1).amax(dim=1) > 0).sum())
    log.info(
        "Train batch mask: shape %s, values %s, %d of %d slices with tumour",
        tuple(mask.shape),
        mask.unique().tolist(),
        n_tumour,
        len(mask),
    )


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    seed_everything(cfg.seed, deterministic=cfg.train.deterministic)
    device = get_device(cfg.device)
    log.info("Device: %s", device)
    log.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))
    if args.dry_run:
        return
    if args.check_data:
        check_data(cfg)
        return

    run_dir = create_run_dir(cfg.paths.output_dir, cfg.experiment_name)
    OmegaConf.save(cfg, run_dir / "config.yaml")
    log.info("Run directory: %s", run_dir)
    data = build_data(cfg)
    log.info("Slices per split: %s", {name: len(ds) for name, ds in data.datasets.items()})

    # Phase 4: build model, loss and optimizer; train on data.loaders["train"] with early
    #          stopping on validation Dice; save the best checkpoint and metrics into run_dir.
    raise NotImplementedError("Model and training loop are built in Phase 4.")


if __name__ == "__main__":
    main()
