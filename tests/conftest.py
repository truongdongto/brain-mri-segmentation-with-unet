from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
import tifffile

from brainseg.config import load_config
from brainseg.data.index import build_slice_index

matplotlib.use("Agg")  # headless plotting in tests

ROOT = Path(__file__).resolve().parents[1]
SITES = ("CS", "DU", "FG", "HT")
SIZE = 32
N_SLICES = 8
TUMOUR_SLICES = range(3, 7)


def _write_scan(data_dir: Path, scan_id: str, brightness: float, tumour_size: int, rng) -> None:
    """Write one synthetic scan: a bright disc (head) on dark noise, with a square tumour that
    is brighter in FLAIR on slices 3-6. Masks are stored as 0/255 like the real data."""
    scan_dir = data_dir / scan_id
    scan_dir.mkdir(parents=True)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    head = (yy - SIZE / 2) ** 2 + (xx - SIZE / 2) ** 2 < (SIZE * 0.4) ** 2
    for idx in range(1, N_SLICES + 1):
        flair = np.where(
            head, brightness + rng.normal(0, 8, head.shape), rng.uniform(0, 5, head.shape)
        )
        mask = np.zeros((SIZE, SIZE), np.uint8)
        if idx in TUMOUR_SLICES:
            top = SIZE // 2 - tumour_size // 2
            left = top + 2  # off-centre, so a horizontal flip moves it
            mask[top : top + tumour_size, left : left + tumour_size] = 255
            flair = np.where(mask > 0, flair + 60, flair)
        image = np.stack([flair * 0.8, flair, flair * 0.9], axis=-1).clip(0, 255).astype(np.uint8)
        tifffile.imwrite(scan_dir / f"{scan_id}_{idx}.tif", image)
        tifffile.imwrite(scan_dir / f"{scan_id}_{idx}_mask.tif", mask)


@pytest.fixture(scope="session")
def lgg_dir(tmp_path_factory) -> Path:
    """Synthetic copy of the dataset layout: 12 scans x 8 slices of 32x32, 4 institutions,
    different brightness and tumour size per scan."""
    data_dir = tmp_path_factory.mktemp("lgg") / "kaggle_3m"
    rng = np.random.default_rng(0)
    patients = []
    for i in range(12):
        patient = f"TCGA_{SITES[i % len(SITES)]}_{1000 + i}"
        _write_scan(data_dir, f"{patient}_20000101", 40 + 10 * i, 2 + i % 8, rng)
        patients.append(patient)
    pd.DataFrame({"Patient": patients}).to_csv(data_dir / "data.csv", index=False)
    return data_dir


@pytest.fixture(scope="session")
def lgg_index(lgg_dir) -> pd.DataFrame:
    """Slice table of the synthetic dataset (shared by tests: do not modify it)."""
    return build_slice_index(lgg_dir)


@pytest.fixture
def make_cfg(tmp_path):
    """Build the default config pointed at temporary files, with small batches, no worker
    processes and no stratification (the synthetic data is too small for it)."""

    def _make(*overrides: str):
        base = [
            f"paths.split_file={tmp_path / 'splits.csv'}",
            f"paths.scan_stats_file={tmp_path / 'scan_stats.csv'}",
            f"paths.output_dir={tmp_path / 'outputs'}",
            "data.num_workers=0",
            "data.stratify=none",
            "data.val_fraction=0.25",
            "data.test_fraction=0.25",
            "train.batch_size=4",
        ]
        return load_config(ROOT / "configs/default.yaml", [*base, *overrides])

    return _make
