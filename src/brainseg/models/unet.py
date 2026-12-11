"""U-Net implemented from scratch (Ronneberger et al., 2015), Phase 4.

Encoder: `depth` levels of DoubleConv + 2x2 max-pooling; the number of channels doubles at
each level (32 -> 64 -> 128 -> 256 -> 512 with the defaults). Decoder: transposed
convolutions upsample, and each level concatenates the encoder features of the same
resolution (skip connections) before a DoubleConv, which restores fine spatial detail lost by
pooling. A 1x1 convolution maps to one logit per pixel; the sigmoid lives in the loss and at
inference, never in the model.

Changes from the original paper: padded 3x3 convolutions (output size = input size) and batch
normalisation after every convolution.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class DoubleConv(nn.Sequential):
    """(3x3 conv -> BatchNorm -> ReLU) x 2. No conv bias: BatchNorm adds its own."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class Down(nn.Sequential):
    """Halve the resolution with 2x2 max-pooling, then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))


class Up(nn.Module):
    """Double the resolution, concatenate the skip connection, then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        # Upsampled (in/2 channels) + skip (in/2 channels) = in_channels.
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Odd input sizes lose a pixel at pooling; pad so that both tensors match.
        dy, dx = skip.shape[-2] - x.shape[-2], skip.shape[-1] - x.shape[-1]
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """U-Net returning one logit per pixel: (B, in_channels, H, W) -> (B, out_channels, H, W).

    Args:
        in_channels: input channels (3: pre-contrast, FLAIR, post-contrast).
        out_channels: output channels (1 for a binary mask).
        base_channels: channels at the first level; doubled at every level below.
        depth: number of poolings (4 by default: 256 px -> 16 px at the bottleneck).
        output_prior: initial predicted probability. The output bias starts at
            log(p / (1 - p)), so the untrained model already predicts "mostly background"
            (EDA: about 1% of pixels are tumour) instead of 50/50, which makes the first
            updates far less noisy (the prior initialisation of Lin et al., 2017).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        output_prior: float | None = 0.01,
    ) -> None:
        super().__init__()
        channels = [base_channels * 2**level for level in range(depth + 1)]
        self.inc = DoubleConv(in_channels, channels[0])
        self.downs = nn.ModuleList(Down(channels[i], channels[i + 1]) for i in range(depth))
        self.ups = nn.ModuleList(Up(channels[i + 1], channels[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(channels[0], out_channels, kernel_size=1)
        if output_prior is not None:
            nn.init.constant_(self.head.bias, math.log(output_prior / (1 - output_prior)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = skips.pop()  # bottleneck
        for up in self.ups:
            x = up(x, skips.pop())
        return self.head(x)
