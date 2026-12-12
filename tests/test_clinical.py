"""Tests for loading data.csv."""

import pandas as pd

from brainseg.data.clinical import GENOMIC_CLUSTERS, load_clinical


def test_load_clinical_indexes_patients_and_keeps_codes(tmp_path):
    pd.DataFrame(
        {
            "Patient": ["TCGA_CS_1", "TCGA_DU_2", "TCGA_HT_3"],
            "RNASeqCluster": [1.0, None, 3.0],
            "neoplasm_histologic_grade": [1.0, 2.0, 2.0],
            "age_at_initial_pathologic": [44.0, 61.5, None],
        }
    ).to_csv(tmp_path / "data.csv", index=False)
    table = load_clinical(tmp_path)
    assert table.index.name == "patient_id" and list(table.index)[0] == "TCGA_CS_1"
    assert str(table.RNASeqCluster.dtype) == "Int64" and table.RNASeqCluster.isna().sum() == 1
    assert table.neoplasm_histologic_grade.tolist() == [1, 2, 2]
    assert table.age_at_initial_pathologic.dtype == float  # age stays continuous
    assert "RNASeqCluster" in GENOMIC_CLUSTERS


def test_load_clinical_reads_the_synthetic_dataset(lgg_dir, lgg_index):
    table = load_clinical(lgg_dir)
    assert set(table.index) == set(lgg_index.patient_id)
