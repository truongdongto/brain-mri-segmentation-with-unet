"""Training and evaluation loops, early stopping and checkpoints (Phase 4)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from brainseg.metrics import SegmentationMeter


def make_scaler(enabled: bool):
    """GradScaler for mixed precision on CUDA, or None when AMP is off."""
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda")  # torch >= 2.3
    except AttributeError:
        return torch.cuda.amp.GradScaler()


def _autocast(device: torch.device, enabled: bool):
    """float16 autocast on CUDA; a no-op elsewhere (CPU and MPS run in float32)."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _to_device(batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    non_blocking = device.type == "cuda"
    images = batch["image"].to(device, non_blocking=non_blocking)
    masks = batch["mask"].to(device, non_blocking=non_blocking)
    return images, masks


def train_one_epoch(
    model: nn.Module,
    loader: Iterable,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler=None,
    grad_clip: float | None = None,
    progress: bool = True,
) -> float:
    """One pass over `loader`; returns the mean training loss per slice."""
    model.train()
    total, count = 0.0, 0
    for batch in tqdm(loader, desc="train", leave=False, disable=not progress):
        images, masks = _to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, scaler is not None):
            logits = model(images)
        loss = loss_fn(logits, masks)  # losses compute in float32
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total += loss.item() * len(images)
        count += len(images)
    return total / count


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: Iterable,
    loss_fn: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    amp: bool = False,
    progress: bool = True,
) -> tuple[dict[str, float], SegmentationMeter]:
    """Loss and segmentation metrics over `loader`, with the model in eval mode.

    Returns the metrics dict ("loss" plus `SegmentationMeter.compute()`) and the meter, whose
    slice and patient tables are used for error analysis.
    """
    model.eval()  # BatchNorm uses its running statistics, not the batch's
    meter = SegmentationMeter(threshold)
    total, count = 0.0, 0
    for batch in tqdm(loader, desc="eval", leave=False, disable=not progress):
        images, masks = _to_device(batch, device)
        with _autocast(device, amp):
            logits = model(images)
        total += loss_fn(logits, masks).item() * len(images)
        count += len(images)
        meter.update(logits, masks, batch["patient_id"], batch["slice_idx"])
    return {"loss": total / count, **meter.compute()}, meter


def overfit_batch(
    model: nn.Module,
    batch: dict,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps: int,
    threshold: float = 0.5,
) -> list[dict[str, float]]:
    """Train repeatedly on one fixed batch; returns loss and Dice every step.

    A sanity check before real training: a correct model, loss and data pipeline drive the
    Dice on a single batch close to 1 within a few hundred steps. If not, something is broken.
    """
    images, masks = _to_device(batch, device)
    history = []
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, masks)
        loss.backward()
        optimizer.step()
        meter = SegmentationMeter(threshold)
        meter.update(logits.detach(), masks, batch["patient_id"], batch["slice_idx"])
        history.append({"step": step, "loss": loss.item(), **meter.compute()})
    return history


class EarlyStopping:
    """Stop when the monitored score has not improved for `patience` epochs (higher is better)."""

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("-inf")
        self.best_epoch = 0
        self.bad_epochs = 0

    def step(self, score: float, epoch: int) -> bool:
        """Record one epoch's score; returns True if it is a new best."""
        if score > self.best + self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = score, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience

    def state_dict(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, state: dict) -> None:
        self.best = state["best"]
        self.best_epoch = state["best_epoch"]
        self.bad_epochs = state["bad_epochs"]


def save_checkpoint(path: str | Path, model: nn.Module, **extra) -> None:
    """Save the model weights plus any state dicts and plain values passed as keywords.

    Objects with a `state_dict()` (optimizer, scheduler, scaler, early stopping) are stored as
    their state dict; everything else (epoch, metrics, config as a dict) must be plain Python
    so that the file loads with `weights_only=True`.
    """
    state = {"model": model.state_dict()}
    for key, value in extra.items():
        if value is not None:
            state[key] = value.state_dict() if hasattr(value, "state_dict") else value
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # never leave a half-written checkpoint behind (e.g. Kaggle timeout)


def load_checkpoint(
    path: str | Path, model: nn.Module, map_location: str | torch.device = "cpu", **targets
) -> dict:
    """Load weights into `model` and state into each keyword target (optimizer=..., etc.).

    Returns the whole checkpoint dict, so plain values (epoch, metrics, config) can be read.
    """
    state = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(state["model"])
    for key, target in targets.items():
        if target is not None and key in state:
            target.load_state_dict(state[key])
    return state
