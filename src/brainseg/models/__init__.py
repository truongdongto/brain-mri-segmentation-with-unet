"""Model definitions and the `build_model(cfg)` factory.

- `unet`: the U-Net implemented from scratch (`unet.py`), the Phase 4 baseline.
- `smp_unet`, `smp_unetplusplus`: U-Net / U-Net++ from segmentation_models_pytorch with a
  pretrained encoder (Phase 5), installed with `pip install -e ".[experiments]"`.
"""

from __future__ import annotations

import math

from omegaconf import DictConfig
from torch import nn

from brainseg.models.unet import UNet

SMP_ARCHITECTURES = {"smp_unet": "Unet", "smp_unetplusplus": "UnetPlusPlus"}


def build_model(cfg: DictConfig) -> nn.Module:
    """Create the model named by `cfg.model.name`. Every model returns logits (B, 1, H, W)."""
    m = cfg.model
    if m.name == "unet":
        return UNet(m.in_channels, m.out_channels, m.base_channels, m.depth, m.output_prior)
    if m.name in SMP_ARCHITECTURES:
        return _build_smp(cfg)
    known = ", ".join(["unet", *SMP_ARCHITECTURES])
    raise ValueError(f"Unknown model {m.name!r}: use one of {known}")


def _build_smp(cfg: DictConfig) -> nn.Module:
    """U-Net or U-Net++ from segmentation_models_pytorch, e.g. with an ImageNet ResNet34 encoder.

    The encoder downsamples 5 times, so height and width must be multiples of 32 (256 is).
    The inputs are per-scan z-scores, close to the zero-mean, unit-variance range the
    ImageNet encoders were trained on, so no ImageNet normalisation is added.
    """
    try:
        import segmentation_models_pytorch as smp
    except ImportError as error:
        raise ImportError(
            f"model.name={cfg.model.name} needs segmentation-models-pytorch: "
            'pip install -e ".[experiments]"'
        ) from error
    m = cfg.model
    model = getattr(smp, SMP_ARCHITECTURES[m.name])(
        encoder_name=m.encoder,
        encoder_weights=m.encoder_weights,  # "imagenet" downloads the weights; None: random
        in_channels=m.in_channels,
        classes=m.out_channels,
    )
    if m.output_prior is not None:  # same prior initialisation as the from-scratch U-Net
        head = model.segmentation_head[0]  # the Conv2d that produces the logits
        nn.init.constant_(head.bias, math.log(m.output_prior / (1 - m.output_prior)))
    return model


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
