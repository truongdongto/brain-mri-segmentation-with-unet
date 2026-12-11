"""Tests for the augmentation pipelines."""

import numpy as np

from brainseg.data.transforms import build_transforms

ALL_OFF = (
    "data.augment.hflip_p=0",
    "data.augment.affine_p=0",
    "data.augment.brightness_contrast_p=0",
    "data.augment.gamma_p=0",
)


def _sample(size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Mid-grey image with a bright rectangle exactly where the mask is 1 (off-centre)."""
    image = np.full((size, size, 3), 60, np.uint8)
    mask = np.zeros((size, size), np.uint8)
    mask[20:36, 24:44] = 1
    image[mask == 1] = 200
    return image, mask


def test_val_transform_changes_nothing(make_cfg):
    transform = build_transforms(make_cfg(), train=False)
    image, mask = _sample()
    if transform is not None:
        out = transform(image=image, mask=mask)
        np.testing.assert_array_equal(out["image"], image)
        np.testing.assert_array_equal(out["mask"], mask)


def test_train_output_keeps_shape_dtype_and_binary_mask(make_cfg):
    transform = build_transforms(make_cfg(), train=True)
    image, mask = _sample()
    for _ in range(20):
        out = transform(image=image, mask=mask)
        assert out["image"].shape == image.shape and out["image"].dtype == np.uint8
        assert out["mask"].shape == mask.shape
        assert set(np.unique(out["mask"]).tolist()) <= {0, 1}


def test_mask_stays_on_the_bright_region(make_cfg):
    transform = build_transforms(make_cfg("data.augment.affine_p=1.0"), train=True)
    image, mask = _sample()
    for _ in range(20):
        out = transform(image=image, mask=mask)
        flair, inside = out["image"][..., 1].astype(float), out["mask"].astype(bool)
        if inside.any():
            assert flair[inside].mean() > flair[~inside].mean() + 50


def test_probabilities_are_read_from_the_config(make_cfg):
    image, mask = _sample()
    off = build_transforms(make_cfg(*ALL_OFF), train=True)(image=image, mask=mask)
    np.testing.assert_array_equal(off["image"], image)
    np.testing.assert_array_equal(off["mask"], mask)

    flip_only = make_cfg(*ALL_OFF, "data.augment.hflip_p=1")
    flipped = build_transforms(flip_only, train=True)(image=image, mask=mask)
    np.testing.assert_array_equal(flipped["image"], image[:, ::-1])
    np.testing.assert_array_equal(flipped["mask"], mask[:, ::-1])
