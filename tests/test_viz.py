import matplotlib.pyplot as plt
import numpy as np

from brainseg.viz import overlay_mask, overlay_prediction, show_sample


def test_overlay_prediction_outlines_truth_and_prediction():
    fig, ax = plt.subplots()
    mask = np.zeros((16, 16))
    mask[4:8, 4:8] = 1
    pred = np.zeros((16, 16))
    pred[5:10, 5:10] = 1
    overlay_prediction(np.zeros((16, 16, 3)), mask, pred, ax=ax)
    assert len(ax.collections) == 2  # one outline each
    plt.close(fig)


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
