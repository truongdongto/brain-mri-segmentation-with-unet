"""Save a few test patients as demo examples: app/examples/<patient>.npz.

Each file holds the patient's slices (`images`, N x 256 x 256 x 3 uint8), manual masks (`masks`,
bool) and slice numbers. The default patients are test patients, never seen in training: a
typical case (3D Dice 0.88 in Phase 6), the best (0.96) and the hardest, a small tumour (0.73).

The examples are data from the LGG MRI Segmentation dataset: check its terms before publishing
them (scripts/deploy_space.py uploads app/examples). app/examples/ is not committed.

Usage (from the repository root):
    uv run python scripts/make_demo_examples.py [PATIENT ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from brainseg.data.index import build_slice_index, read_image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ["TCGA_CS_4944", "TCGA_HT_8114", "TCGA_DU_7294"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("patients", nargs="*", default=DEFAULT)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/kaggle_3m")
    parser.add_argument("--out", type=Path, default=ROOT / "app/examples")
    args = parser.parse_args()

    index = build_slice_index(args.data_dir)
    split = pd.read_csv(ROOT / "data/splits.csv").set_index("patient_id").split
    args.out.mkdir(parents=True, exist_ok=True)
    for patient in args.patients:
        if split.get(patient) != "test":
            print(f"Warning: {patient} is not a test patient; the model may have trained on it")
        rows = index[index.patient_id == patient].sort_values("slice_idx")
        if rows.empty:
            raise SystemExit(f"Unknown patient {patient}")
        images = np.stack([read_image(path) for path in rows.image_path])
        masks = np.stack([read_image(path) > 0 for path in rows.mask_path])
        path = args.out / f"{patient}.npz"
        np.savez_compressed(path, images=images, masks=masks, slice_idx=rows.slice_idx.to_numpy())
        size = path.stat().st_size / 1e6
        print(f"{path.relative_to(ROOT)}: {len(rows)} slices, {size:.1f} MB")


if __name__ == "__main__":
    main()
