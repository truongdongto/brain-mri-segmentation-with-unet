"""Segment a scan outside the training pipeline: the Gradio demo (Phase 8).

A scan is a stack of axial slices in the dataset's format: HxWx3 uint8, channels pre-contrast,
FLAIR and post-contrast. Preparation follows training:

- A single-channel slice is repeated over the three channels. The dataset itself does this for
  the 10 scans without pre- or post-contrast (EDA), so the model has seen such inputs.
- Slices of another size are resized to the training size, and the probability is resized back.
- The scan is z-scored with statistics pooled over its own slices inside the head region, as in
  training. With only a few slices of a scan, these statistics are less reliable than with all.

The checkpoint is a run's best.pt (weights, metrics and the full config of the run).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from skimage.transform import resize
from torch import nn

from brainseg.data.preprocessing import image_stats, normalize_image
from brainseg.models import build_model

_SLICE_NUMBER = re.compile(r"(\d+)(_mask)?\.\w+$", re.IGNORECASE)


def to_rgb(image: np.ndarray) -> np.ndarray:
    """An HxW, HxWx1, HxWx3 or HxWx4 image as HxWx3 uint8 (grey repeated, alpha dropped)."""
    image = np.asarray(image)
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3 or image.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected a 2D image with 1, 3 or 4 channels, got shape {image.shape}")
    image = np.repeat(image, 3, axis=-1) if image.shape[-1] == 1 else image[..., :3]
    if image.dtype != np.uint8:
        top = float(image.max())
        scale = 255.0 / top if top > 255 else 1.0  # e.g. 16-bit images
        image = np.clip(np.round(image.astype(np.float64) * scale), 0, 255).astype(np.uint8)
    return image


def split_scan_files(paths: Sequence[str | Path]) -> tuple[list[Path], dict[int, Path]]:
    """Order the slice files of one scan and pair them with their masks.

    Files are named like the dataset (`<scan>_<n>.tif`, masks `<scan>_<n>_mask.tif`); the slice
    number `n` gives the order. Returns the image paths in slice order and the masks by slice
    number. Files without a number keep their name order, after the numbered ones.
    """
    images, masks = [], {}
    for path in map(Path, paths):
        match = _SLICE_NUMBER.search(path.name)
        if match and match.group(2):
            masks[int(match.group(1))] = path
        else:
            images.append((int(match.group(1)) if match else None, path.name, path))
    images.sort(key=lambda item: (item[0] is None, item[0] or 0, item[1]))
    return [path for _, _, path in images], masks


def slice_number(path: str | Path) -> int | None:
    """The slice number in a dataset-style file name, or None."""
    match = _SLICE_NUMBER.search(Path(path).name)
    return int(match.group(1)) if match else None


@dataclass
class Segmenter:
    """A trained model with the preprocessing of its run."""

    model: nn.Module
    cfg: DictConfig
    device: torch.device

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> Segmenter:
        state = torch.load(path, map_location=device, weights_only=True)
        cfg = OmegaConf.create(state["config"])
        if cfg.data.get("input_mode", "2d") != "2d":
            raise ValueError("Only models trained on single slices (input_mode 2d) are supported")
        cfg.model.encoder_weights = None  # the checkpoint holds every weight: no download
        model = build_model(cfg)
        model.load_state_dict(state["model"])
        return cls(model.to(device).eval(), cfg, torch.device(device))

    @property
    def threshold(self) -> float:
        return float(self.cfg.train.threshold)

    @torch.inference_mode()
    def predict(self, images: Sequence[np.ndarray], batch_size: int = 8) -> np.ndarray:
        """Tumour probability (N x H x W, float32) for the slices of one scan, in their order.

        All slices must have the same size; the output has that size.
        """
        slices = [to_rgb(image) for image in images]
        if not slices:
            raise ValueError("No slices to segment")
        shape = slices[0].shape[:2]
        if any(image.shape[:2] != shape for image in slices):
            raise ValueError("All slices of a scan must have the same size")
        size = (int(self.cfg.data.image_size),) * 2
        if shape != size:
            slices = [
                resize(image, size, order=1, preserve_range=True, anti_aliasing=True).astype(
                    np.uint8
                )
                for image in slices
            ]
        mean, std = image_stats(slices, float(self.cfg.data.head_threshold))
        clip = self.cfg.data.clip
        x = np.stack([normalize_image(image, mean, std, clip) for image in slices])
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
        probs = []
        for start in range(0, len(x), batch_size):
            logits = self.model(x[start : start + batch_size].to(self.device))
            probs.append(torch.sigmoid(logits.float())[:, 0].cpu().numpy())
        probs = np.concatenate(probs)
        if shape != size:
            probs = resize(probs, (len(probs), *shape), order=1, preserve_range=True)
        return probs.astype(np.float32)
