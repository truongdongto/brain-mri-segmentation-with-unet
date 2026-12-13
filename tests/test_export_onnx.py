"""Tests for the ONNX export of the static demo (scripts/export_onnx.py)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from brainseg.engine import save_checkpoint
from brainseg.models import build_model

ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/export_onnx.py"


def test_export_matches_pytorch_and_writes_settings(tmp_path, make_cfg):
    cfg = make_cfg("model.base_channels=4", "model.depth=2", "data.image_size=32")
    model = build_model(cfg).eval()
    checkpoint = tmp_path / "best.pt"
    config = OmegaConf.to_container(cfg, resolve=True)
    save_checkpoint(checkpoint, model, metrics={"dice_3d": 0.5}, config=config)
    out = tmp_path / "space"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--checkpoint", str(checkpoint), "--out", str(out)],
        check=True,
        capture_output=True,
    )
    meta = json.loads((out / "model.json").read_text())
    assert meta["image_size"] == 32 and meta["threshold"] == 0.5 and meta["clip"] == 5.0

    import torch

    session = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(1).normal(size=(5, 3, 32, 32)).astype(np.float32)  # batch of 5
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(session.run(None, {"image": x})[0], expected, atol=1e-4)
