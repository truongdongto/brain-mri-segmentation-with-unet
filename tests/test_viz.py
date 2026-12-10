import matplotlib.pyplot as plt
import numpy as np

from brainseg.viz import overlay_mask, show_sample


def test_show_sample_has_four_panels():
    image = np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16), np.uint8)
    mask[4:8, 4:8] = 255
    fig = show_sample(image, mask, title="sample")
    assert len(fig.axes) == 4
    plt.close(fig)


def test_overlay_mask_skips_empty_mask():
    fig, ax = plt.subplots()
    overlay_mask(np.zeros((8, 8, 3)), np.zeros((8, 8)), ax=ax)
    assert len(ax.images) == 1  # only the MRI channel, no overlay layer
    plt.close(fig)
