"""Gradio demo: FLAIR abnormality segmentation in brain MRI of lower-grade glioma (Phase 8).

Run locally from the repository root with `make demo`, or on Hugging Face Spaces (deployed with
`scripts/deploy_space.py`). The model comes from BRAINSEG_CHECKPOINT (a local best.pt) or, if
that is not set, is downloaded from the Hugging Face model repo named in BRAINSEG_MODEL_REPO.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import gradio as gr
import numpy as np

from brainseg.data.index import read_image
from brainseg.features import shape_features
from brainseg.inference import Segmenter, slice_number, split_scan_files, to_rgb
from brainseg.viz import overlay_rgb

EXAMPLES = Path(__file__).resolve().parent / "examples"  # <patient>.npz: images, masks

INTRO = """# Brain MRI segmentation: lower-grade glioma

A U-Net with an ImageNet-pretrained ResNet34 encoder outlines the FLAIR abnormality on each \
axial slice of a brain MRI scan. On 17 test patients it reaches a mean per-patient 3D Dice of \
**0.87** ([project and evaluation](https://github.com/truongdongto/brain-mri-segmentation-with-unet)).

- **Examples:** three test patients that the model never saw during training, with the manual \
mask in green: a typical case, the best one, and the hardest one (a small tumour).
- **Your own scan:** upload the slices of **one** scan, in the format of the [LGG MRI \
Segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation): \
256 × 256 TIF or PNG with three channels (pre-contrast, FLAIR, post-contrast), or FLAIR only. \
Name the files `<scan>_<slice number>.tif` so they are put in order. Add `<scan>_<n>_mask.tif` \
files to compare with a manual mask. Intensities are normalised over the uploaded slices, as in \
training, so upload the whole scan rather than a few slices."""

DISCLAIMER = """**Research and education only. Not a medical device; do not use it for diagnosis \
or treatment.** The model was trained on 76 patients of one public dataset and may fail on \
other scanners, protocols or diseases."""


@functools.cache
def segmenter() -> Segmenter:
    """Load the model once, from a local checkpoint or the Hugging Face Hub."""
    checkpoint = os.environ.get("BRAINSEG_CHECKPOINT")
    if not checkpoint:
        repo = os.environ.get("BRAINSEG_MODEL_REPO")
        if not repo:
            raise RuntimeError("Set BRAINSEG_CHECKPOINT (a best.pt) or BRAINSEG_MODEL_REPO")
        from huggingface_hub import hf_hub_download

        checkpoint = hf_hub_download(repo, "model.pt")
    return Segmenter.from_checkpoint(checkpoint)


def example_names() -> list[str]:
    return sorted(path.stem for path in EXAMPLES.glob("*.npz"))


def load_example(name: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(EXAMPLES / f"{name}.npz") as example:
        return example["images"], example["masks"].astype(bool)


def load_upload(paths: list[str]) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Uploaded slices in slice order, and their manual masks if every slice has one."""
    image_paths, mask_paths = split_scan_files(paths)
    if not image_paths:
        raise gr.Error("Upload at least one slice image.")
    images = [to_rgb(read_image(path)) for path in image_paths]
    numbers = [slice_number(path) for path in image_paths]
    masks = None
    if mask_paths and all(number in mask_paths for number in numbers):
        masks = []
        for number in numbers:
            mask = read_image(mask_paths[number])
            masks.append((mask.max(axis=-1) if mask.ndim == 3 else mask) > 0)
        masks = np.stack(masks)
    return images, masks


def _value(value: float, digits: int = 2) -> str:
    return "–" if value is None or np.isnan(value) else f"{value:.{digits}f}"


def summarise(pred: np.ndarray, masks: np.ndarray | None) -> str:
    """Markdown table of the tumour measured on the prediction (and the manual mask)."""
    model = shape_features(pred)
    if model["volume"] == 0:
        return "**No tumour found** on these slices."
    manual = shape_features(masks) if masks is not None else None
    rows = [
        ("Tumour volume (voxels)", "volume", 0),
        ("Slices with tumour", "n_slices", 0),
        ("Largest section (pixels)", "max_area", 0),
        ("Solidity (1 = convex)", "solidity", 2),
        ("Circularity (1 = disc)", "circularity", 2),
        ("Eccentricity (0 = round)", "eccentricity", 2),
    ]
    header = "| | Model |" + (" Manual mask |" if manual else "")
    lines = [header, "|---|---:|" + ("---:|" if manual else "")]
    for label, key, digits in rows:
        line = f"| {label} | {_value(model[key], digits)} |"
        lines.append(line + (f" {_value(manual[key], digits)} |" if manual else ""))
    text = "\n".join(lines)
    if manual:
        tp = np.logical_and(pred, masks).sum()
        denominator = pred.sum() + masks.sum()
        dice = 2 * tp / denominator if denominator else 1.0
        text = f"**3D Dice against the manual mask: {dice:.3f}**\n\n" + text
    note = "\n\nSizes are in voxels and pixels: the images carry no physical spacing."
    return text + note


def render(state: dict, index: int) -> np.ndarray:
    masks = state["masks"]
    truth = masks[index] if masks is not None else None
    return overlay_rgb(state["images"][index], state["pred"][index], truth)


def segment(images, masks):
    """Predict a scan; returns the state, the slice slider, the picture and the summary."""
    model = segmenter()
    try:
        probs = model.predict(list(images))
    except ValueError as error:
        raise gr.Error(str(error)) from error
    pred = probs >= model.threshold
    state = {"images": np.stack(list(images)), "masks": masks, "pred": pred}
    areas = pred.sum(axis=(1, 2))
    shown = int(areas.argmax()) if areas.any() else len(pred) // 2
    slider = gr.update(maximum=max(len(pred) - 1, 1), value=shown, visible=len(pred) > 1)
    return state, slider, render(state, shown), summarise(pred, masks)


def on_example(name: str | None):
    if not name:
        raise gr.Error("Choose an example scan.")
    return segment(*load_example(name))


def on_upload(files: list[str] | None):
    if not files:
        raise gr.Error("Upload the slices of one scan.")
    return segment(*load_upload(files))


def on_slide(state: dict | None, index: float):
    return render(state, int(index)) if state else None


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Brain MRI LGG segmentation") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1):
                example = gr.Dropdown(
                    choices=example_names(), label="Example scan (test patient)", value=None
                )
                example_button = gr.Button("Segment example", variant="primary")
                files = gr.File(
                    file_count="multiple",
                    file_types=[".tif", ".tiff", ".png", ".jpg", ".jpeg"],
                    label="Or upload the slices of one scan",
                )
                upload_button = gr.Button("Segment upload")
                summary = gr.Markdown()
            with gr.Column(scale=2):
                picture = gr.Image(
                    label="FLAIR · red: model · green: manual mask", type="numpy", height=512
                )
                slider = gr.Slider(0, 1, value=0, step=1, label="Slice", visible=False)
        state = gr.State()
        outputs = [state, slider, picture, summary]
        example_button.click(on_example, inputs=example, outputs=outputs)
        upload_button.click(on_upload, inputs=files, outputs=outputs)
        slider.change(on_slide, inputs=[state, slider], outputs=picture)
        gr.Markdown(DISCLAIMER)
    return demo


if __name__ == "__main__":
    segmenter()  # fail at start-up, not at the first click, if the model cannot be loaded
    build_demo().launch()
