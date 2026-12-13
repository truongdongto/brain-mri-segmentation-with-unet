"""Draw the README's overview figure: the chosen model on three test patients.

For a typical case, the easiest and the hardest test patient, shows the slice with the largest
manual tumour section, with the manual outline in green and the prediction in red. Uses the test
predictions cached in Phase 6 by `brainseg.evaluate` (seed 42); nothing is predicted again.

Usage (from the repository root, after notebook 06):
    uv run python scripts/make_overview_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from brainseg.data.index import build_slice_index, read_image  # noqa: E402
from brainseg.evaluate import predict_run  # noqa: E402
from brainseg.viz import overlay_prediction  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PATIENTS = {
    "TCGA_CS_4944": "typical case",
    "TCGA_HT_8114": "easiest",
    "TCGA_DU_7294": "hardest: a small tumour",
}


def main() -> None:
    run = next((ROOT / "outputs/phase5/final").glob("*_final-r34-sampler-ft-s42"))
    if not (run / "probs_test.npz").exists():
        raise SystemExit("No cached test predictions: run notebooks/06_test_evaluation.ipynb")
    prediction = predict_run(run, "test")  # read from the cache
    pred = prediction.probs >= 0.5
    paths = build_slice_index(ROOT / "data/raw/kaggle_3m").set_index(["patient_id", "slice_idx"])
    patients = prediction.slices.patient_id.to_numpy()

    fig, axes = plt.subplots(1, len(PATIENTS), figsize=(12, 4.6), layout="constrained")
    for ax, (patient, label) in zip(axes, PATIENTS.items(), strict=True):
        rows = np.flatnonzero(patients == patient)
        both = 2 * (pred[rows] & prediction.masks[rows]).sum()
        dice = both / (pred[rows].sum() + prediction.masks[rows].sum())
        i = rows[prediction.masks[rows].sum(axis=(1, 2)).argmax()]
        slice_idx = int(prediction.slices.slice_idx.iloc[i])
        image = read_image(paths.image_path.loc[(patient, slice_idx)])
        title = f"{label}\n{patient}, 3D Dice {dice:.2f}"
        overlay_prediction(image, prediction.masks[i], pred[i], ax=ax, title=title)
    out = ROOT / "reports/figures/overview_examples.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
