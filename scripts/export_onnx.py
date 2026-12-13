"""Export the demo model to ONNX for the static Hugging Face Space (inference in the browser).

Writes, in --out (default space/):
- model.onnx: input `image` (N x 3 x H x W float32, z-scored as in training), output `logits`
  (N x 1 x H x W). The batch size is dynamic.
- model.json: what the browser must reproduce (image size, head threshold, clip, threshold) and
  where the model comes from.

Checks the export with ONNX Runtime against PyTorch: on random inputs, and on the example scans
in app/examples (if any), where the masks must be identical. With --reference DIR, also writes
the PyTorch model input, masks and 3D Dice of each example, which space/dev/check_pipeline.mjs
compares with the JavaScript pipeline of the static demo.

Usage (from the repository root):
    uv run python scripts/export_onnx.py --checkpoint outputs/phase5/final/<run>/best.pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from brainseg.data.preprocessing import image_stats, normalize_image
from brainseg.inference import Segmenter

ROOT = Path(__file__).resolve().parents[1]


def normalised_scan(segmenter: Segmenter, images: np.ndarray) -> np.ndarray:
    """The model input of a scan, exactly as `Segmenter.predict` builds it (256 x 256 slices)."""
    cfg = segmenter.cfg
    mean, std = image_stats(list(images), float(cfg.data.head_threshold))
    x = np.stack([normalize_image(image, mean, std, cfg.data.clip) for image in images])
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the demo model to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="a run's best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "space")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--reference", type=Path, help="write Python results for the JS check")
    args = parser.parse_args()

    segmenter = Segmenter.from_checkpoint(args.checkpoint)
    model, cfg = segmenter.model, segmenter.cfg
    size = int(cfg.data.image_size)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "model.onnx"
    torch.onnx.export(
        model,
        torch.randn(2, 3, size, size),
        str(path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    # 1. Random inputs, in the range of z-scores
    x = np.random.default_rng(0).normal(0, 1.5, size=(3, 3, size, size)).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    got = session.run(None, {"image": x})[0]
    print(f"Random inputs: largest logit difference {np.abs(got - expected).max():.2e}")

    # 2. The example scans: masks (logit >= 0, i.e. probability >= 0.5) must be identical
    threshold = math.log(segmenter.threshold / (1 - segmenter.threshold))
    reference = {}
    for example in sorted((ROOT / "app/examples").glob("*.npz")):
        with np.load(example) as data:
            if data["images"].shape[1:3] != (size, size):
                print(f"{example.stem}: skipped, slices are not {size} x {size}")
                continue
            x = normalised_scan(segmenter, data["images"])
            truth = data["masks"].astype(np.uint8)
        with torch.no_grad():
            expected = model(torch.from_numpy(x)).numpy()
        got = session.run(None, {"image": x})[0]
        differing = int(((got >= threshold) != (expected >= threshold)).sum())
        print(f"{example.stem}: {differing} mask pixels differ between ONNX and PyTorch")
        if args.reference:
            args.reference.mkdir(parents=True, exist_ok=True)
            pred = (expected[:, 0] >= threshold).astype(np.uint8)
            x.astype(np.float32).tofile(args.reference / f"{example.stem}.input.f32")
            pred.tofile(args.reference / f"{example.stem}.pred.u8")
            dice = 2 * (pred & truth).sum() / (pred.sum() + truth.sum())
            reference[example.stem] = {"dice": float(dice), "volume": int(pred.sum())}
    if args.reference:
        (args.reference / "summary.json").write_text(json.dumps(reference, indent=2) + "\n")

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    meta = {
        "source": args.checkpoint.parent.name,
        "input": "image",
        "output": "logits",
        "image_size": size,
        "channels": ["pre-contrast", "FLAIR", "post-contrast"],
        "head_threshold": float(cfg.data.head_threshold),
        "clip": float(cfg.data.clip),
        "threshold": segmenter.threshold,
        "validation_dice_3d": float(state["metrics"]["dice_3d"]),
    }
    (args.out / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    print(f"{shown}: {path.stat().st_size / 1e6:.0f} MB; settings in model.json")


if __name__ == "__main__":
    main()
