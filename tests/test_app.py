"""Tests for the Gradio demo (app/app.py), with a tiny untrained model."""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from brainseg.engine import save_checkpoint
from brainseg.models import build_model

gr = pytest.importorskip("gradio")
APP = Path(__file__).resolve().parents[1] / "app/app.py"


@pytest.fixture
def app(tmp_path, make_cfg, monkeypatch):
    """The app module, reading a tiny checkpoint and examples from temporary files."""
    cfg = make_cfg("model.base_channels=4", "model.depth=2", "data.image_size=32")
    checkpoint = tmp_path / "best.pt"
    save_checkpoint(checkpoint, build_model(cfg), config=OmegaConf.to_container(cfg, resolve=True))
    monkeypatch.setenv("BRAINSEG_CHECKPOINT", str(checkpoint))
    spec = importlib.util.spec_from_file_location("demo_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.EXAMPLES = tmp_path / "examples"
    return module


def _scan_files(lgg_dir: Path, tmp_path: Path, with_masks: bool) -> list[str]:
    scan_dir = sorted(p for p in lgg_dir.iterdir() if p.is_dir())[0]
    out = tmp_path / "upload"
    out.mkdir()
    for path in scan_dir.glob("*.tif"):
        if with_masks or not path.stem.endswith("_mask"):
            shutil.copy(path, out / path.name)
    return [str(p) for p in sorted(out.iterdir(), reverse=True)]  # any order


def test_upload_with_masks_is_segmented_in_slice_order(app, lgg_dir, tmp_path):
    state, slider, picture, summary = app.on_upload(_scan_files(lgg_dir, tmp_path, True))
    assert state["images"].shape == (8, 32, 32, 3) and state["pred"].shape == (8, 32, 32)
    assert state["masks"].sum() > 0  # masks paired with their slices
    assert state["masks"][:2].sum() == 0  # synthetic tumour starts at slice 3
    assert picture.shape == (64, 64, 3)
    assert slider["maximum"] == 7 and slider["visible"]
    assert "3D Dice" in summary or "No tumour" in summary
    assert app.on_slide(state, 3).shape == (64, 64, 3)
    assert app.on_slide(None, 0) is None


def test_upload_without_masks_and_examples(app, lgg_dir, tmp_path):
    state, _, _, summary = app.on_upload(_scan_files(lgg_dir, tmp_path, False))
    assert state["masks"] is None and "3D Dice" not in summary

    app.EXAMPLES.mkdir()
    images = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    images[:, 6:26, 6:26] = 80  # a head-like disc is not needed: any bright region counts
    masks = np.zeros((3, 32, 32), dtype=bool)
    np.savez_compressed(app.EXAMPLES / "P1.npz", images=images, masks=masks)
    assert app.example_names() == ["P1"]
    state, _, _, _ = app.on_example("P1")
    assert state["pred"].shape == (3, 32, 32)
    with pytest.raises(gr.Error):
        app.on_example(None)
    with pytest.raises(gr.Error):
        app.on_upload([])


def test_summary_reports_measurements_and_dice(app):
    pred = np.zeros((2, 16, 16), dtype=bool)
    pred[0, 4:10, 4:10] = True
    truth = np.zeros_like(pred)
    truth[0, 4:10, 4:12] = True
    text = app.summarise(pred, truth)
    assert "Tumour volume (voxels) | 36 | 48" in text
    assert f"{2 * 36 / (36 + 48):.3f}" in text
    assert "No tumour found" in app.summarise(np.zeros_like(pred), None)


def test_demo_builds(app):
    assert isinstance(app.build_demo(), gr.Blocks)


def test_deploy_dry_run_lists_the_space_files(tmp_path):
    import subprocess
    import sys

    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"0" * 1000)
    script = Path(__file__).resolve().parents[1] / "scripts/deploy_space.py"
    args = [sys.executable, str(script), "--checkpoint", str(checkpoint), "--dry-run"]
    gradio = subprocess.run([*args, "--kind", "gradio"], capture_output=True, text=True)
    out = gradio.stdout
    assert "Space (gradio, private)" in out and "app.py" in out and "requirements.txt" in out
    assert "MODEL_CARD.md" not in out.split("Space")[1] and ".gitkeep" not in out
    out = subprocess.run(
        [*args, "--kind", "gradio", "--no-examples"], capture_output=True, text=True
    )
    assert "examples/" not in out.stdout


def test_space_lists_only_the_page_files(tmp_path):
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts/deploy_space.py"
    spec = importlib.util.spec_from_file_location("deploy_space", script)
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    for name in (
        "index.html",
        "app.js",
        "dev/check_pipeline.mjs",
        "examples/a.bin.gz",
        ".DS_Store",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    files = deploy.space_files(tmp_path, [*deploy.COMMON_IGNORE, "dev/*"])
    assert files == ["app.js", "examples/a.bin.gz", "index.html"]
