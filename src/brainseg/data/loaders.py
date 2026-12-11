"""DataLoaders with reproducible shuffling and optional rebalancing samplers (Phase 3).

EDA: 65% of slices contain no tumour, and scans have 20-88 slices. The baseline keeps the
natural mix (`sampler: none`); the two samplers are options to compare in Phase 5:
- tumour_weighted: tumour slices make up `tumour_fraction` of each epoch's draws.
- patient_balanced: every patient is drawn equally often, whatever its number of slices.

Worker processes: use them on Linux (Kaggle, Colab). On macOS PyTorch can only share tensors
through `torch_shm_manager` processes, which keep Python's multiprocessing resource tracker
alive, so the program hangs at exit after a DataLoader with workers has run. Keep
`data.num_workers=0` there.
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from brainseg.utils import seed_worker

log = logging.getLogger(__name__)


def sample_weights(slices: pd.DataFrame, mode: str, tumour_fraction: float = 0.5) -> np.ndarray:
    """Per-slice sampling weights for `WeightedRandomSampler` (they need not sum to 1)."""
    if mode == "tumour_weighted":
        tumour = slices.has_tumor.to_numpy(bool)
        n_tumour, n_empty = tumour.sum(), (~tumour).sum()
        if n_tumour == 0 or n_empty == 0:
            return np.ones(len(slices))
        return np.where(tumour, tumour_fraction / n_tumour, (1 - tumour_fraction) / n_empty)
    if mode == "patient_balanced":
        per_patient = slices.groupby("patient_id").patient_id.transform("size").to_numpy()
        return 1.0 / per_patient
    raise ValueError(f"Unknown sampler {mode!r}: use none, tumour_weighted or patient_balanced")


def build_dataloaders(cfg: DictConfig, datasets: dict[str, Dataset]) -> dict[str, DataLoader]:
    """One DataLoader per split.

    train: shuffled (or drawn by the configured sampler), last incomplete batch dropped.
    val/test: in dataset order, nothing dropped. Shuffling and sampling are seeded with
    `cfg.seed`; datasets used with a sampler must expose a `slices` table.
    """
    if sys.platform == "darwin" and cfg.data.num_workers > 0:
        log.warning(
            "data.num_workers=%d on macOS: the process may hang at exit (torch_shm_manager "
            "keeps the multiprocessing resource tracker alive). Use data.num_workers=0 locally.",
            cfg.data.num_workers,
        )
    loaders = {}
    for name, dataset in datasets.items():
        train = name == "train"
        generator = torch.Generator().manual_seed(cfg.seed)
        sampler = None
        if train and cfg.data.sampler != "none":
            weights = sample_weights(dataset.slices, cfg.data.sampler, cfg.data.tumour_fraction)
            sampler = WeightedRandomSampler(
                torch.as_tensor(weights, dtype=torch.double),
                num_samples=len(dataset),
                replacement=True,
                generator=generator,
            )
        loaders[name] = DataLoader(
            dataset,
            batch_size=cfg.train.batch_size,
            shuffle=train and sampler is None,
            sampler=sampler,
            drop_last=train,
            num_workers=cfg.data.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=cfg.data.num_workers > 0,
        )
    return loaders
