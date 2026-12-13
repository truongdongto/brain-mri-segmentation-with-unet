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


def test_overlay_rgb_draws_outlines_in_colour():
    from brainseg.viz import overlay_rgb

    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[..., 1] = 100
    truth = np.zeros((16, 16), dtype=bool)
    truth[2:8, 2:8] = True
    pred = np.zeros((16, 16), dtype=bool)
    pred[9:14, 9:14] = True
    rgb = overlay_rgb(image, pred, truth, scale=2)
    assert rgb.shape == (32, 32, 3) and rgb.dtype == np.uint8
    red = (rgb == [255, 0, 0]).all(axis=-1)
    green = (rgb == [0, 255, 0]).all(axis=-1)
    assert red[18:28, 18:28].any() and not red[:16, :16].any()
    assert green[4:16, 4:16].any() and not green[16:, 16:].any()
    assert (overlay_rgb(image) == overlay_rgb(image)[..., :1]).all()  # grey only without masks
