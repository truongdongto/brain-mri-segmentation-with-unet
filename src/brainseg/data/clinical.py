"""Clinical and genomic data of the patients (data.csv), for Phase 7.

data.csv has one row per patient. Apart from age, every column is an integer code, and the
dataset does not document what the codes mean (EDA). They are therefore kept as categories and
not renamed; look them up in the TCGA lower-grade glioma publications before naming any group.

Columns that cannot be tested (EDA): `tumor_tissue_site` has one value, and `race` and
`ethnicity` are almost all one group. `death01` only says whether the patient died, without a
follow-up time, so it does not support a survival analysis.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

GENOMIC_CLUSTERS = (
    "RNASeqCluster",
    "MethylationCluster",
    "miRNACluster",
    "CNCluster",
    "RPPACluster",
    "OncosignCluster",
    "COCCluster",
)
CONTINUOUS = ("age_at_initial_pathologic",)


def load_clinical(data_dir: str | Path) -> pd.DataFrame:
    """data.csv indexed by patient_id; codes as nullable integers (missing values stay <NA>)."""
    table = pd.read_csv(Path(data_dir) / "data.csv").rename(columns={"Patient": "patient_id"})
    table = table.set_index("patient_id")
    for column in table.columns:
        if column not in CONTINUOUS:
            table[column] = table[column].astype("Int64")
    return table
