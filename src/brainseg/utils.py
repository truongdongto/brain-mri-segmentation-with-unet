"""Reproducibility and hardware helpers."""

from __future__ import annotations

import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs).

    `deterministic=True` also makes cuDNN deterministic: bit-reproducible but
    slower. Leave it off for experiments; turn it on to debug a surprising result.
    """
    random.seed(seed)
    # The legacy global RNG is seeded on purpose: Albumentations and other libraries draw from it.
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """DataLoader `worker_init_fn`: give each worker's NumPy/random a distinct,
    reproducible seed (Albumentations draws from them).

    Use together with `DataLoader(..., generator=torch.Generator().manual_seed(seed))`
    so the shuffling order is reproducible too.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)  # noqa: NPY002
    random.seed(worker_seed)


def get_device(preferred: str = "auto") -> torch.device:
    """Return `preferred`, or with "auto" the best available: CUDA > MPS > CPU."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_run_dir(root: str | Path, name: str) -> Path:
    """Create `root/<YYYYmmdd-HHMMSS>_<name>/` to hold one run's config, logs and checkpoints."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(root) / f"{stamp}_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir
