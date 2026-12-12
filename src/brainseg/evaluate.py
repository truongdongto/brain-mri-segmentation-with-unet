"""Evaluate trained runs on the validation or test split (Phase 6).

1. Prediction: a run's best.pt predicts every slice of the split once. With test-time
   augmentation (TTA) the probability is averaged with that of the horizontally flipped image,
   flipped back. Probabilities are cached in the run folder (probs_<split>[_tta].npz, float16),
   so thresholds and post-processing can be compared without predicting again.
2. Scoring: threshold -> post-processing per patient volume (postprocess.py) ->
   SegmentationMeter, the same metrics as during training.
3. Several runs (e.g. the three seeds of one configuration) are scored one by one; with
   `--ensemble` the mean of their probabilities is scored as well.

Usage (from the repository root; the data paths come from --config, i.e. this machine):
    python -m brainseg.evaluate outputs/phase5/final/*_final-r34-sampler-ft-s* --split val
    python -m brainseg.evaluate RUN [RUN ...] --split val --tta --postprocess min_size
    python -m brainseg.evaluate RUN [RUN ...] --split test --config configs/evaluation.yaml

Defaults come from the `evaluate` section of --config; flags override them. The test split is
for the final, one-time evaluation, after every choice has been made on validation.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from brainseg.config import DEFAULT_CONFIG, load_config, load_run_config
from brainseg.data.pipeline import build_data
from brainseg.engine import load_checkpoint
from brainseg.metrics import SegmentationMeter
from brainseg.models import build_model
from brainseg.postprocess import METHODS, MIN_SIZE, postprocess_slices

log = logging.getLogger(__name__)
SPLITS = ("val", "test")


@dataclass
class Prediction:
    """Tumour probabilities of one run (or an ensemble) on every slice of a split."""

    probs: np.ndarray  # float16 (N, H, W)
    masks: np.ndarray  # bool (N, H, W), ground truth
    slices: pd.DataFrame  # patient_id and slice_idx of each row, in dataset order


@dataclass
class Evaluation:
    """Metrics of each run (one row per run, plus "ensemble" if requested) and their meters."""

    metrics: pd.DataFrame
    meters: dict[str, SegmentationMeter] = field(default_factory=dict)


def load_model(
    run_dir: str | Path, overrides: Sequence[str] = (), device: str | torch.device = "cpu"
) -> tuple[DictConfig, nn.Module]:
    """The run's config (with `overrides`) and its best checkpoint, in eval mode on `device`."""
    # The checkpoint holds every weight: skip downloading pretrained encoder weights first
    cfg = load_run_config(run_dir, [*overrides, "model.encoder_weights=null"])
    model = build_model(cfg)
    load_checkpoint(Path(run_dir) / "best.pt", model, map_location=device)
    return cfg, model.to(device).eval()


@torch.inference_mode()
def predict_probabilities(
    model: nn.Module, loader: Iterable[dict], device: str | torch.device = "cpu", tta: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Tumour probability (float16, N x H x W) and ground truth (bool) for every batch.

    With `tta`, the image is also flipped horizontally (the axis of the training flips) and the
    two probabilities, the second flipped back, are averaged.
    """
    probs, masks = [], []
    for batch in loader:
        image = batch["image"].to(device)
        prob = torch.sigmoid(model(image).float())
        if tta:
            flipped = torch.sigmoid(model(image.flip(-1)).float()).flip(-1)
            prob = (prob + flipped) / 2
        probs.append(prob[:, 0].cpu().numpy().astype(np.float16))
        masks.append((batch["mask"][:, 0] > 0.5).numpy())
    return np.concatenate(probs), np.concatenate(masks)


def _cache_path(run_dir: Path, split: str, tta: bool) -> Path:
    return run_dir / f"probs_{split}{'_tta' if tta else ''}.npz"


def _load_cache(path: Path) -> Prediction:
    with np.load(path, allow_pickle=False) as cached:
        slices = pd.DataFrame(
            {"patient_id": cached["patient_id"], "slice_idx": cached["slice_idx"]}
        )
        return Prediction(cached["probs"], cached["masks"], slices)


def predict_run(
    run_dir: str | Path,
    split: str = "val",
    tta: bool = False,
    overrides: Sequence[str] = (),
    device: str | torch.device = "cpu",
    cache: bool = True,
    data_cache: dict | None = None,
) -> Prediction:
    """Probabilities of a run's best checkpoint on `split`, from the cache when it is current.

    The cache is current when it is newer than best.pt (a run resumed later is predicted
    again). `data_cache` (a dict) lets several runs share the built datasets.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}: use one of {SPLITS}")
    run_dir = Path(run_dir)
    path, checkpoint = _cache_path(run_dir, split, tta), run_dir / "best.pt"
    current = path.exists() and (
        not checkpoint.exists() or path.stat().st_mtime >= checkpoint.stat().st_mtime
    )
    if cache and current:
        return _load_cache(path)

    cfg, model = load_model(run_dir, overrides, device)
    key = (cfg.data.input_mode, cfg.paths.data_dir, cfg.paths.split_file)
    data_cache = {} if data_cache is None else data_cache
    if key not in data_cache:
        data_cache[key] = build_data(cfg)
    loader = data_cache[key].loaders[split]
    start = time.perf_counter()
    probs, masks = predict_probabilities(model, loader, device, tta)
    slices = loader.dataset.slices[["patient_id", "slice_idx"]].reset_index(drop=True)
    log.info(
        "Predicted %d %s slices with %s%s in %.0f s",
        len(probs),
        split,
        run_dir.name,
        " (TTA)" if tta else "",
        time.perf_counter() - start,
    )
    if cache:
        np.savez_compressed(
            path,
            probs=probs,
            masks=masks,
            patient_id=slices.patient_id.to_numpy(str),
            slice_idx=slices.slice_idx.to_numpy(),
        )
    return Prediction(probs, masks, slices)


def ensemble(predictions: Sequence[Prediction]) -> Prediction:
    """Mean probability of several predictions of the same slices (e.g. three seeds)."""
    if not predictions:
        raise ValueError("Nothing to ensemble")
    first = predictions[0]
    total = np.zeros(first.probs.shape, dtype=np.float32)
    for prediction in predictions:
        if not prediction.slices.equals(first.slices):
            raise ValueError("The predictions do not cover the same slices in the same order")
        total += prediction.probs
    return Prediction((total / len(predictions)).astype(np.float16), first.masks, first.slices)


def score(
    prediction: Prediction,
    threshold: float = 0.5,
    method: str = "none",
    min_size: int = MIN_SIZE,
) -> SegmentationMeter:
    """Threshold, post-process per patient volume, and fill a SegmentationMeter."""
    preds = postprocess_slices(prediction.probs >= threshold, prediction.slices, method, min_size)
    meter = SegmentationMeter(threshold)
    meter.update_binary(
        torch.from_numpy(preds),
        torch.from_numpy(prediction.masks),
        list(prediction.slices.patient_id),
        prediction.slices.slice_idx.tolist(),
    )
    return meter


def evaluate_runs(
    run_dirs: Sequence[str | Path],
    split: str = "val",
    tta: bool = False,
    threshold: float = 0.5,
    method: str = "none",
    min_size: int = MIN_SIZE,
    with_ensemble: bool = False,
    overrides: Sequence[str] = (),
    device: str | torch.device = "cpu",
    cache: bool = True,
) -> Evaluation:
    """Score every run on `split` with the same settings (plus their ensemble if requested)."""
    data_cache: dict = {}
    predictions, meters = {}, {}
    for run_dir in run_dirs:
        name = Path(run_dir).name
        prediction = predict_run(run_dir, split, tta, overrides, device, cache, data_cache)
        meters[name] = score(prediction, threshold, method, min_size)
        if with_ensemble:
            predictions[name] = prediction
    if with_ensemble and len(predictions) > 1:
        meters["ensemble"] = score(
            ensemble(list(predictions.values())), threshold, method, min_size
        )
    metrics = pd.DataFrame({name: meter.compute() for name, meter in meters.items()}).T
    return Evaluation(metrics, meters)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained runs on the validation or test split."
    )
    parser.add_argument("runs", nargs="+", type=Path, help="run folders containing best.pt")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="YAML whose `evaluate` section gives the default settings and whose `paths` "
        "point at the data on this machine (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="average with the prediction of the horizontally flipped image",
    )
    parser.add_argument("--threshold", type=float, help="probability counted as tumour")
    parser.add_argument("--postprocess", choices=METHODS, help="post-processing per patient")
    parser.add_argument("--min-size", type=int, help="smallest 3D component kept, in voxels")
    parser.add_argument("--ensemble", action="store_true", help="also score the mean of the runs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--run-paths",
        action="store_true",
        help="keep the data paths saved in each run instead of those of --config",
    )
    parser.add_argument("--no-cache", action="store_true", help="always predict again")
    parser.add_argument(
        "--output-dir", type=Path, help="default: outputs/evaluation/<timestamp>_<split>"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Evaluation:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config)
    settings = OmegaConf.to_container(cfg.evaluate)
    for key, value in {
        "tta": args.tta,
        "threshold": args.threshold,
        "postprocess": args.postprocess,
        "min_size": args.min_size,
    }.items():
        if value is not None:
            settings[key] = value
    overrides = ["data.num_workers=0"]
    if not args.run_paths:  # runs trained on Kaggle saved Kaggle paths
        paths = cfg.paths
        overrides += [
            f"paths.data_dir={paths.data_dir}",
            f"paths.split_file={paths.split_file}",
            f"paths.scan_stats_file={paths.scan_stats_file}",
        ]
    if args.split == "test":
        log.warning("TEST split: evaluate once, after every choice has been made on validation")
    log.info("Settings: %s", settings)

    evaluation = evaluate_runs(
        args.runs,
        args.split,
        tta=settings["tta"],
        threshold=settings["threshold"],
        method=settings["postprocess"],
        min_size=settings["min_size"],
        with_ensemble=args.ensemble,
        overrides=overrides,
        device=args.device,
        cache=not args.no_cache,
    )

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.output_dir or Path(cfg.paths.output_dir) / "evaluation" / f"{stamp}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    runs = evaluation.metrics.drop(index="ensemble", errors="ignore")
    summary = pd.DataFrame({"mean": runs.mean(), "std": runs.std()}).T  # over runs, not ensemble
    table = pd.concat([evaluation.metrics, summary])
    table.to_csv(out / "metrics.csv", index_label="run")
    for name, meter in evaluation.meters.items():
        meter.patient_table().to_csv(out / f"{name}_patients.csv")
        meter.slice_table().to_csv(out / f"{name}_slices.csv", index=False)
    record = {
        "split": args.split,
        "runs": [str(run) for run in args.runs],
        "ensemble": args.ensemble,
        "settings": settings,
        "config": str(args.config),
        "git_commit": _git_commit(),
    }
    (out / "settings.json").write_text(json.dumps(record, indent=2))
    columns = ["dice_3d", "iou_3d", "dice_tumour_slices", "empty_fp_rate", "dice_pixels"]
    print(table[columns].round(4).to_string())
    log.info("Results in %s", out)
    return evaluation


if __name__ == "__main__":
    main()
