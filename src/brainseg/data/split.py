"""Patient-level train/val/test split (Phase 3).

Never split by slice: neighbouring slices of one patient are nearly identical, so a
slice-level split leaks test information into training and inflates Dice.

EDA decisions: one scan per patient (110 patients); stratify by tumour-volume tertile, because
volume varies 45x between patients, and keep every large institution (DU, HT, CS, FG) in each
split. Stratifying on volume alone left FG out of the validation set (seed 42), so the default
key is `strata` (volume bin x institution) from `scan_summary`.

`train.py` calls `load_or_create_split`, which creates the split once with
`make_patient_split`, validates it and saves it to `data/splits.csv` for every later run.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SPLITS = ("train", "val", "test")


def make_patient_split(
    scans: pd.DataFrame,
    val_fraction: float,
    test_fraction: float,
    seed: int,
    stratify: str | None = "strata",
) -> pd.DataFrame:
    """Assign every patient to exactly one of train / val / test.

    Args:
        scans: one row per scan, from `brainseg.data.index.scan_summary`
            (columns include patient_id, volume_bin, institution and strata).
        val_fraction, test_fraction: shares of *patients*, e.g. 0.15 and 0.15.
        seed: random seed, so that the split is reproducible.
        stratify: column whose distribution every split should keep, or None.

    Returns:
        DataFrame with columns `patient_id` and `split` (one of SPLITS), one row per patient,
        sorted by patient_id.

    Two stratified draws: first the test set from all patients, then the validation set from
    the rest. The second fraction is rescaled because it is a share of the remaining patients:
    0.15 of all patients is 0.15 / 0.85 of what is left after the test draw.
    """
    # The unit of the split is the patient. Here each patient has one scan; with several
    # scans per patient, the first scan's stratum would represent the patient.
    patients = scans.drop_duplicates("patient_id").set_index("patient_id")
    labels = patients[stratify] if stratify else None

    rest, test = train_test_split(
        patients.index, test_size=test_fraction, random_state=seed, stratify=labels
    )
    rest_labels = labels.loc[rest] if labels is not None else None
    train, val = train_test_split(
        rest,
        test_size=val_fraction / (1 - test_fraction),
        random_state=seed,
        stratify=rest_labels,
    )

    parts = [
        pd.DataFrame({"patient_id": ids, "split": name})
        for name, ids in (("train", train), ("val", val), ("test", test))
    ]
    return pd.concat(parts).sort_values("patient_id", ignore_index=True)


def validate_split(split: pd.DataFrame, scans: pd.DataFrame) -> None:
    """Raise ValueError unless every patient in `scans` has exactly one known split."""
    problems = []
    duplicated = split.patient_id[split.patient_id.duplicated()].unique()
    if len(duplicated):
        problems.append(f"patients in more than one row, e.g. {sorted(duplicated)[:5]}")
    unknown = set(split.split) - set(SPLITS)
    if unknown:
        problems.append(f"unknown split names {sorted(unknown)}")
    missing = set(scans.patient_id) - set(split.patient_id)
    if missing:
        problems.append(f"{len(missing)} patients without a split, e.g. {sorted(missing)[:5]}")
    extra = set(split.patient_id) - set(scans.patient_id)
    if extra:
        problems.append(f"{len(extra)} unknown patients, e.g. {sorted(extra)[:5]}")
    if problems:
        raise ValueError("Invalid patient split: " + "; ".join(problems))


def load_or_create_split(
    path: str | Path,
    scans: pd.DataFrame,
    val_fraction: float,
    test_fraction: float,
    seed: int,
    stratify: str | None = "strata",
) -> pd.DataFrame:
    """Reuse the split saved at `path`; if there is none yet, create, validate and save it.

    Commit the file: every experiment must use the same split, and it must never be redrawn
    after looking at test results. `stratify="none"` is treated as no stratification.
    """
    path = Path(path)
    if path.exists():
        split = pd.read_csv(path)
        validate_split(split, scans)
        return split
    stratify = None if stratify in (None, "none") else stratify
    split = make_patient_split(scans, val_fraction, test_fraction, seed, stratify)
    validate_split(split, scans)
    split = split[["patient_id", "split"]].sort_values("patient_id", ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(path, index=False)
    return split


def subset_split(split: pd.DataFrame, max_patients: int | None, seed: int) -> pd.DataFrame:
    """Keep about `max_patients` patients in the same train/val/test proportions (>= 1 each).

    For quick debugging runs only (`data.max_patients`); the saved split is not changed.
    """
    if not max_patients or max_patients >= len(split):
        return split
    parts = []
    for _, group in split.groupby("split"):
        n = max(1, round(len(group) * max_patients / len(split)))
        parts.append(group.sample(n=min(n, len(group)), random_state=seed))
    return pd.concat(parts).sort_values("patient_id", ignore_index=True)


def summarize_split(split: pd.DataFrame, scans: pd.DataFrame) -> pd.DataFrame:
    """One row per split: patients, slices, tumour-slice share, median tumour volume, and the
    number of patients per volume bin and per institution."""
    df = scans.merge(split, on="patient_id")
    summary = df.groupby("split").agg(
        patients=("patient_id", "nunique"),
        slices=("n_slices", "sum"),
        tumour_slices=("n_tumor_slices", "sum"),
        median_volume=("tumor_volume", "median"),
    )
    summary["tumour_slice_share"] = (summary.tumour_slices / summary.slices).round(3)
    by_bin = pd.crosstab(df.split, df.volume_bin)
    by_bin.columns = by_bin.columns.astype(str)
    by_site = pd.crosstab(df.split, df.institution)
    table = pd.concat([summary, by_bin, by_site], axis=1).reindex(list(SPLITS))
    return table.fillna(0)
