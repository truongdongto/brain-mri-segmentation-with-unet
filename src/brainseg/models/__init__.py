"""Model definitions and the `build_model(cfg)` factory."""

from __future__ import annotations

from omegaconf import DictConfig
from torch import nn

from brainseg.models.unet import UNet


def build_model(cfg: DictConfig) -> nn.Module:
    """Create the model named by `cfg.model.name` (Phase 5 adds pretrained encoders)."""
    m = cfg.model
    if m.name == "unet":
        return UNet(m.in_channels, m.out_channels, m.base_channels, m.depth, m.output_prior)
    raise ValueError(f"Unknown model {m.name!r}")


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
