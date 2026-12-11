"""Build the whole data pipeline from a config: index -> split -> stats -> datasets -> loaders."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from brainseg.data.dataset import BrainMRIDataset
from brainseg.data.index import build_slice_index, scan_summary
from brainseg.data.loaders import build_dataloaders
from brainseg.data.preprocessing import load_or_compute_scan_stats
from brainseg.data.split import SPLITS, load_or_create_split, subset_split
from brainseg.data.transforms import build_transforms


@dataclass
class DataBundle:
    index: pd.DataFrame  # every slice
    scans: pd.DataFrame  # one row per scan
    split: pd.DataFrame  # patient_id -> train / val / test (after max_patients subsetting)
    scan_stats: pd.DataFrame
    datasets: dict[str, BrainMRIDataset]
    loaders: dict[str, DataLoader]


def build_data(cfg: DictConfig) -> DataBundle:
    """Create (or reload) the patient split and build one Dataset and DataLoader per split."""
    index = build_slice_index(cfg.paths.data_dir)
    scans = scan_summary(index)
    split = load_or_create_split(
        cfg.paths.split_file,
        scans,
        cfg.data.val_fraction,
        cfg.data.test_fraction,
        cfg.seed,
        cfg.data.stratify,
    )
    split = subset_split(split, cfg.data.max_patients, cfg.seed)
    used = index[index.patient_id.isin(split.patient_id)]
    scan_stats = load_or_compute_scan_stats(
        used, cfg.paths.scan_stats_file, cfg.data.head_threshold
    )
    datasets = {
        name: BrainMRIDataset(
            index,
            split.patient_id[split.split == name].tolist(),
            scan_stats,
            transform=build_transforms(cfg, train=name == "train"),
            clip=cfg.data.clip,
            input_mode=cfg.data.input_mode,
        )
        for name in SPLITS
    }
    loaders = build_dataloaders(cfg, datasets)
    return DataBundle(index, scans, split, scan_stats, datasets, loaders)
