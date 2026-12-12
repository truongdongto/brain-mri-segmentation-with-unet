"""Training entry point.

Usage:
    python -m brainseg.train --config configs/default.yaml               # train
    python -m brainseg.train --config configs/debug.yaml train.epochs=5  # with overrides
    python -m brainseg.train --config configs/kaggle.yaml --dry-run      # check config only
    python -m brainseg.train --config configs/default.yaml --check-data  # build data, show a batch
    python -m brainseg.train --config configs/default.yaml --overfit-batch 200   # sanity check
    python -m brainseg.train --resume outputs/<run> [train.epochs=80]    # continue a run

A run directory `outputs/<timestamp>_<experiment_name>/` holds config.yaml, history.csv (one
row per epoch), best.pt (best validation 3D Dice), last.pt (everything needed to resume),
summary.json, and the validation results of the best epoch per patient (val_patients.csv) and
per slice (val_slices.csv), so error analysis needs no new predictions.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import default_collate

from brainseg.config import load_config, load_run_config
from brainseg.data.pipeline import build_data
from brainseg.data.split import summarize_split
from brainseg.engine import (
    EarlyStopping,
    evaluate,
    load_checkpoint,
    make_scaler,
    overfit_batch,
    save_checkpoint,
    train_one_epoch,
)
from brainseg.losses import BCELoss, build_loss
from brainseg.metrics import SegmentationMeter
from brainseg.models import build_model, count_parameters
from brainseg.tracking import make_tracker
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
    mode.add_argument(
        "--overfit-batch",
        type=int,
        metavar="STEPS",
        help="sanity check: train STEPS steps on one batch of tumour slices; Dice should near 1",
    )
    mode.add_argument(
        "--resume",
        metavar="RUN_DIR",
        help="continue the run in RUN_DIR from its last.pt, using its config.yaml",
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


def run_overfit(cfg: DictConfig, device: torch.device, steps: int) -> list[dict]:
    """Overfit one fixed batch of tumour slices and log how loss and Dice evolve."""
    data = build_data(cfg)
    train = data.datasets["train"]
    tumour = np.flatnonzero(train.slices.has_tumor.to_numpy(bool))[: cfg.train.batch_size]
    batch = default_collate([train[int(i)] for i in tumour])  # augmented once, then fixed
    model = build_model(cfg).to(device)
    loss_fn = build_loss(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)

    # Initial-loss check: with the prior initialisation the untrained model predicts about
    # `output_prior` everywhere, so its BCE should be close to that of a constant prediction.
    with torch.no_grad():
        images, masks = batch["image"].to(device), batch["mask"].to(device)
        initial_bce = BCELoss()(model(images), masks).item()
    p, share = cfg.model.output_prior, masks.float().mean().item()
    expected = -(share * math.log(p) + (1 - share) * math.log(1 - p))
    log.info(
        "Initial BCE %.3f; a constant prediction of %.2f on this batch (%.1f%% tumour pixels) "
        "gives %.3f",
        initial_bce,
        p,
        100 * share,
        expected,
    )

    history = overfit_batch(model, batch, loss_fn, optimizer, device, steps, cfg.train.threshold)
    for row in history[:: max(1, steps // 10)] + [history[-1]]:
        log.info("step %4d | loss %.4f | Dice %.4f", row["step"], row["loss"], row["dice_pixels"])
    final = history[-1]["dice_pixels"]
    verdict = "passed" if final >= 0.9 else "FAILED: look for a bug in model, loss or data"
    log.info("Overfit check %s (Dice %.3f after %d steps)", verdict, final, steps)
    return history


def save_val_tables(meter: SegmentationMeter, run_dir: Path) -> None:
    """Write the per-patient and per-slice validation results of one epoch to the run folder."""
    meter.patient_table().to_csv(run_dir / "val_patients.csv")  # index: patient_id
    meter.slice_table().to_csv(run_dir / "val_slices.csv", index=False)


def _log_epoch(row: dict, epochs: int, improved: bool) -> None:
    log.info(
        "epoch %3d/%d | train loss %.4f | val loss %.4f | val 3D Dice %.4f | "
        "tumour-slice Dice %.4f | empty-slice FP %.1f%% | lr %.1e | %.0fs%s",
        row["epoch"],
        epochs,
        row["train_loss"],
        row["val_loss"],
        row["val_dice_3d"],
        row["val_dice_tumour_slices"],
        100 * row["val_empty_fp_rate"],
        row["lr"],
        row["seconds"],
        " *" if improved else "",
    )


def fit(cfg: DictConfig, run_dir: Path, device: torch.device, resume: bool = False) -> dict:
    """Train with early stopping on validation 3D Dice; write checkpoints and history."""
    data = build_data(cfg)
    model = build_model(cfg).to(device)
    n_params = count_parameters(model)
    loss_fn = build_loss(cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg.train.scheduler_factor,
        patience=cfg.train.scheduler_patience,
        min_lr=cfg.train.min_lr,
    )
    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    scaler = make_scaler(use_amp)
    stopper = EarlyStopping(cfg.train.early_stopping_patience)
    config = OmegaConf.to_container(cfg, resolve=True)

    history: list[dict] = []
    start_epoch = 1
    if resume:
        state = load_checkpoint(
            run_dir / "last.pt",
            model,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            stopper=stopper,
        )
        start_epoch = state["epoch"] + 1
        history = pd.read_csv(run_dir / "history.csv").to_dict("records")
        history = [row for row in history if row["epoch"] < start_epoch]
        log.info(
            "Resuming from epoch %d; best val 3D Dice so far %.4f (epoch %d)",
            start_epoch,
            stopper.best,
            stopper.best_epoch,
        )

    log.info(
        "Model %s: %s trainable parameters | device %s | AMP %s | %s train / %s val slices",
        cfg.model.name,
        f"{n_params:,}",
        device,
        use_amp,
        len(data.datasets["train"]),
        len(data.datasets["val"]),
    )
    tracker = make_tracker(cfg, run_dir)
    # Progress bars only in an interactive terminal: in Kaggle "Save & Run All" or a log file
    # every bar update would become a line of its own.
    progress = sys.stderr.isatty()
    for epoch in range(start_epoch, cfg.train.epochs + 1):
        if stopper.should_stop:
            break
        start, lr = time.perf_counter(), optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(
            model,
            data.loaders["train"],
            loss_fn,
            optimizer,
            device,
            scaler,
            cfg.train.grad_clip,
            progress=progress,
        )
        val, meter = evaluate(
            model,
            data.loaders["val"],
            loss_fn,
            device,
            cfg.train.threshold,
            use_amp,
            progress=progress,
        )
        scheduler.step(val["dice_3d"])
        improved = stopper.step(val["dice_3d"], epoch)

        row = {"epoch": epoch, "train_loss": train_loss, "lr": lr}
        row.update({f"val_{name}": value for name, value in val.items()})
        row["seconds"] = time.perf_counter() - start
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if improved:
            save_checkpoint(run_dir / "best.pt", model, epoch=epoch, metrics=val, config=config)
            save_val_tables(meter, run_dir)
        save_checkpoint(
            run_dir / "last.pt",
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            stopper=stopper,
            epoch=epoch,
            config=config,
        )
        tracker.log(row, step=epoch)
        _log_epoch(row, cfg.train.epochs, improved)
        if stopper.should_stop:
            log.info("Early stopping: no improvement for %d epochs", stopper.patience)
    tracker.finish()

    best = max(history, key=lambda r: r["val_dice_3d"])
    summary = {
        "run_dir": str(run_dir),
        "device": str(device),
        "parameters": n_params,
        "epochs_run": len(history),
        "stopped_early": stopper.should_stop,
        "best_epoch": int(best["epoch"]),
        "best_val": {k.removeprefix("val_"): float(v) for k, v in best.items() if "val_" in k},
        "median_epoch_seconds": statistics.median(row["seconds"] for row in history),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info(
        "Best val 3D Dice %.4f at epoch %d; summary in %s",
        best["val_dice_3d"],
        best["epoch"],
        run_dir / "summary.json",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> dict | list | None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.resume:
        cfg = load_run_config(args.resume, args.overrides)
    else:
        cfg = load_config(args.config, args.overrides)

    seed_everything(cfg.seed, deterministic=cfg.train.deterministic)
    device = get_device(cfg.device)
    log.info("Device: %s", device)
    log.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))
    if args.dry_run:
        return None
    if args.check_data:
        check_data(cfg)
        return None
    if args.overfit_batch:
        return run_overfit(cfg, device, args.overfit_batch)

    if args.resume:
        run_dir = Path(args.resume)
    else:
        run_dir = create_run_dir(cfg.paths.output_dir, cfg.experiment_name)
    OmegaConf.save(cfg, run_dir / "config.yaml")  # on resume, keeps overrides such as epochs
    log.info("Run directory: %s", run_dir)
    return fit(cfg, run_dir, device, resume=bool(args.resume))


if __name__ == "__main__":
    main()
