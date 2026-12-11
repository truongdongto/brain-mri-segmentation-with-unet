"""Plotting helpers shared by the notebooks, evaluation and the demo app."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from brainseg.data.index import CHANNEL_NAMES

FLAIR = CHANNEL_NAMES.index("FLAIR")


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    ax: Axes | None = None,
    channel: int = FLAIR,
    color: str = "red",
    alpha: float = 0.35,
    title: str | None = None,
) -> Axes:
    """Show one channel of `image` in grey with `mask` filled and outlined on top."""
    ax = ax or plt.gca()
    ax.imshow(image[..., channel], cmap="gray")
    mask = np.asarray(mask) > 0
    if mask.any():
        ax.imshow(np.ma.masked_where(~mask, mask), cmap=ListedColormap([color]), alpha=alpha)
        ax.contour(mask, levels=[0.5], colors=[color], linewidths=1)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    return ax


def overlay_prediction(
    image: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray,
    ax: Axes | None = None,
    channel: int = FLAIR,
    title: str | None = None,
) -> Axes:
    """One channel in grey with the ground truth outlined in green and the prediction in red."""
    ax = ax or plt.gca()
    ax.imshow(image[..., channel], cmap="gray")
    for outline, color in ((mask, "lime"), (pred, "red")):
        outline = np.asarray(outline) > 0
        if outline.any():
            ax.contour(outline, levels=[0.5], colors=[color], linewidths=1)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    return ax


def show_sample(image: np.ndarray, mask: np.ndarray, title: str | None = None) -> Figure:
    """Four panels: the three MRI channels, then FLAIR with the mask overlaid."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ch, (ax, name) in enumerate(zip(axes[:3], CHANNEL_NAMES, strict=True)):
        ax.imshow(image[..., ch], cmap="gray")
        ax.set_title(name)
        ax.set_axis_off()
    overlay_mask(image, mask, ax=axes[3], title="FLAIR + mask")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
