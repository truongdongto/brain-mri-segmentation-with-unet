import math

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from brainseg.data.dataset import BrainMRIDataset
from brainseg.data.preprocessing import compute_scan_stats
from brainseg.engine import (
    EarlyStopping,
    evaluate,
    load_checkpoint,
    overfit_batch,
    save_checkpoint,
    train_one_epoch,
)
from brainseg.losses import BCEDiceLoss
from brainseg.models.unet import UNet

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tumour_batch(lgg_index):
    """8 synthetic tumour slices (32x32) from 4 patients, as one batch."""
    stats = compute_scan_stats(lgg_index)
    ds = BrainMRIDataset(lgg_index, sorted(lgg_index.patient_id.unique())[4:8], stats)
    tumour = np.flatnonzero(ds.slices.has_tumor.to_numpy(bool))[:8]
    return default_collate([ds[int(i)] for i in tumour])


def test_early_stopping_counts_epochs_without_improvement():
    stopper = EarlyStopping(patience=2)
    assert stopper.step(0.5, epoch=1) and not stopper.should_stop
    assert not stopper.step(0.4, epoch=2) and not stopper.should_stop
    assert not stopper.step(0.5, epoch=3) and stopper.should_stop  # equal is not better
    assert stopper.best_epoch == 1
    restored = EarlyStopping(patience=2)
    restored.load_state_dict(stopper.state_dict())
    assert restored.should_stop and restored.best == 0.5


def test_checkpoint_round_trip(tmp_path):
    model = UNet(base_channels=4, depth=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.randn(2, 3, 16, 16)).mean().backward()
    optimizer.step()
    stopper = EarlyStopping(3)
    stopper.step(0.7, epoch=4)
    save_checkpoint(
        tmp_path / "last.pt",
        model,
        optimizer=optimizer,
        stopper=stopper,
        epoch=4,
        metrics={"dice_3d": 0.7},
        config={"seed": 1},
    )

    other = UNet(base_channels=4, depth=2)
    other_optimizer = torch.optim.AdamW(other.parameters(), lr=1e-3)
    other_stopper = EarlyStopping(3)
    state = load_checkpoint(
        tmp_path / "last.pt", other, optimizer=other_optimizer, stopper=other_stopper
    )
    assert state["epoch"] == 4 and state["metrics"]["dice_3d"] == 0.7
    for a, b in zip(model.state_dict().values(), other.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert other_optimizer.state_dict()["state"]  # Adam moments restored
    assert other_stopper.best == 0.7
    assert not (tmp_path / "last.tmp").exists()


def test_train_one_epoch_updates_weights_and_evaluate_reports_metrics(tumour_batch):
    torch.manual_seed(0)
    model = UNet(base_channels=4, depth=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters()]
    loader = [tumour_batch, tumour_batch]
    loss = train_one_epoch(
        model, loader, BCEDiceLoss(), optimizer, CPU, grad_clip=1.0, progress=False
    )
    assert math.isfinite(loss)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))

    metrics, meter = evaluate(model, loader, BCEDiceLoss(), CPU, progress=False)
    assert {"loss", "dice_3d", "dice_tumour_slices", "empty_fp_rate"} <= set(metrics)
    assert len(meter.slice_table()) == 16
    assert not model.training


def test_overfitting_one_batch_reaches_a_high_dice(tumour_batch):
    torch.manual_seed(0)
    model = UNet(base_channels=8, depth=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    history = overfit_batch(model, tumour_batch, BCEDiceLoss(), optimizer, CPU, steps=150)
    assert history[-1]["loss"] < history[0]["loss"]
    assert history[-1]["dice_pixels"] > 0.9
