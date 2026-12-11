"""Albumentations augmentation pipelines (Phase 3).

Where they run in the Dataset: read the uint8 image and the {0, 1} mask -> these transforms ->
per-scan z-score (`preprocessing.normalize_image`) -> tensors. So the transforms receive a
uint8 HxWx3 image and a uint8 HxW mask, and return the same types and shapes.

EDA decisions; every parameter comes from `cfg.data.augment`:
- HorizontalFlip: tumours are evenly split between the hemispheres (54% / 46%).
- Affine (small rotation, shift, scale): heads are centred and fill about 42% of the image.
  In Albumentations 2.x, A.Affine replaces the deprecated ShiftScaleRotate.
- RandomBrightnessContrast and RandomGamma: brightness differs a lot between scans.
- No vertical flip: a brain flipped top to bottom is not a realistic image.
Albumentations resamples masks with nearest-neighbour interpolation, so they stay binary,
and fills the corners exposed by rotation with 0, the same value as the background.
"""

from __future__ import annotations

import albumentations as A
from omegaconf import DictConfig


def build_transforms(cfg: DictConfig, train: bool) -> A.Compose | None:
    """Return the training augmentation pipeline, or None for val/test (no augmentation).

    Usage: `out = transform(image=image, mask=mask)`, then `out["image"]` and `out["mask"]`.
    Spatial transforms move image and mask together; intensity transforms touch the image only.
    """
    if not train:
        return None
    aug = cfg.data.augment
    return A.Compose(
        [
            # Spatial: applied identically to image and mask.
            A.HorizontalFlip(p=aug.hflip_p),
            A.Affine(
                rotate=(-aug.rotate_limit, aug.rotate_limit),
                translate_percent=(-aug.shift_limit, aug.shift_limit),
                scale=(1 - aug.scale_limit, 1 + aug.scale_limit),
                p=aug.affine_p,
            ),
            # Intensity: image only. Runs before the per-scan z-score, so the model still sees
            # standardised inputs, with some residual brightness variation to be robust to.
            A.RandomBrightnessContrast(
                brightness_limit=aug.brightness_limit,
                contrast_limit=aug.contrast_limit,
                p=aug.brightness_contrast_p,
            ),
            A.RandomGamma(gamma_limit=tuple(aug.gamma_limit), p=aug.gamma_p),
        ]
    )
