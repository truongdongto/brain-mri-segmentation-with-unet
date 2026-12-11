import numpy as np
import pandas as pd
import pytest
from torch.utils.data import Dataset

from brainseg.data.loaders import build_dataloaders, sample_weights


class FakeDataset(Dataset):
    """6 patients (12 or 4 slices each); every third slice has a tumour."""

    def __init__(self):
        rows = [
            {"patient_id": f"P{p}", "has_tumor": s % 3 == 0}
            for p in range(6)
            for s in range(12 if p % 2 else 4)
        ]
        self.slices = pd.DataFrame(rows)

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, i):
        return {"i": i, "has_tumor": int(self.slices.has_tumor[i])}


def test_tumour_weighted_weights_reach_the_target_share():
    slices = FakeDataset().slices
    for target in (0.3, 0.5):
        w = sample_weights(slices, "tumour_weighted", tumour_fraction=target)
        assert w[slices.has_tumor.to_numpy()].sum() / w.sum() == pytest.approx(target)


def test_patient_balanced_weights_give_each_patient_the_same_total():
    slices = FakeDataset().slices
    w = pd.Series(sample_weights(slices, "patient_balanced"))
    totals = w.groupby(slices.patient_id).sum()
    assert np.allclose(totals, totals.iloc[0])


def test_unknown_sampler_is_rejected():
    with pytest.raises(ValueError, match="Unknown sampler"):
        sample_weights(FakeDataset().slices, "oversample")


def test_train_is_shuffled_reproducibly_and_val_is_in_order(make_cfg):
    def first_batch(name):
        loaders = build_dataloaders(make_cfg(), {"train": FakeDataset(), "val": FakeDataset()})
        return next(iter(loaders[name]))["i"].tolist()

    assert first_batch("train") == first_batch("train")
    assert first_batch("train") != [0, 1, 2, 3]
    assert first_batch("val") == [0, 1, 2, 3]
    loaders = build_dataloaders(make_cfg(), {"train": FakeDataset(), "val": FakeDataset()})
    assert len(loaders["train"]) == len(FakeDataset()) // 4  # last partial batch dropped


def test_tumour_weighted_sampler_rebalances_batches(make_cfg):
    cfg = make_cfg("data.sampler=tumour_weighted", "data.tumour_fraction=0.5")
    loader = build_dataloaders(cfg, {"train": FakeDataset()})["train"]
    drawn = [t for _ in range(10) for batch in loader for t in batch["has_tumor"].tolist()]
    assert np.mean(drawn) == pytest.approx(0.5, abs=0.08)  # natural share is 1/3
