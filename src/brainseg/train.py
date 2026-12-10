"""Training entry point.

Usage:
    python -m brainseg.train --config configs/default.yaml
    python -m brainseg.train --config configs/debug.yaml train.lr=3e-4 train.epochs=5
    python -m brainseg.train --config configs/kaggle.yaml --dry-run   # check config only
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from omegaconf import OmegaConf

from brainseg.config import load_config
from brainseg.utils import create_run_dir, get_device, seed_everything

log = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a brain MRI segmentation model.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve and print the config, then exit without training",
    )
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. train.lr=3e-4")
    return parser.parse_args(argv)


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

    run_dir = create_run_dir(cfg.paths.output_dir, cfg.experiment_name)
    OmegaConf.save(cfg, run_dir / "config.yaml")
    log.info("Run directory: %s", run_dir)

    # Phase 3: load/create the patient-level split, build Datasets and DataLoaders.
    # Phase 4: build model, loss and optimizer; train with early stopping on val Dice;
    #          save the best checkpoint and metrics history into run_dir.
    raise NotImplementedError("Training loop is built in Phase 3 (data) and Phase 4 (model).")


if __name__ == "__main__":
    main()
