"""Tests for agreement statistics, association tests and FDR."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from brainseg.stats import association, association_table, bland_altman, fdr_bh, icc

# Shrout & Fleiss (1979), Table 2: 6 targets rated by 4 judges; ICC(2,1) = 0.29
SHROUT_FLEISS = np.array(
    [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
)


def test_icc_reproduces_shrout_and_fleiss():
    assert icc(SHROUT_FLEISS) == pytest.approx(0.29, abs=0.005)


def test_icc_is_one_for_identical_methods_and_penalises_bias():
    truth = np.array([10.0, 20.0, 35.0, 50.0, 80.0])
    assert icc(np.column_stack([truth, truth])) == pytest.approx(1.0)
    biased = icc(np.column_stack([truth, truth + 15]))  # same ranking, systematic offset
    assert biased < 0.95
    assert stats.pearsonr(truth, truth + 15)[0] == pytest.approx(1.0)  # correlation misses it
    with pytest.raises(ValueError, match="Missing"):
        icc(np.array([[1.0, np.nan], [2.0, 2.0], [3.0, 3.0]]))


def test_bland_altman_absolute_and_relative():
    reference = np.array([100.0, 200.0, 300.0, 400.0])
    result = bland_altman(reference, reference + [10, 10, 30, 30])
    assert result["bias"] == pytest.approx(20)
    assert result["loa_high"] - result["bias"] == pytest.approx(
        1.96 * np.std([10, 10, 30, 30], ddof=1)
    )
    relative = bland_altman(reference, reference * 1.1, relative=True)
    assert relative["bias"] == pytest.approx(100 * 0.1 / 1.05)  # (m - r) / mean(m, r)
    assert relative["sd"] == pytest.approx(0, abs=1e-9)
    with pytest.raises(ValueError):
        bland_altman([1, 2], [1, 2, 3])


def _patients(n):
    return pd.Index([f"P{i:03d}" for i in range(n)], name="patient_id")


def test_kruskal_wallis_finds_separated_groups_and_drops_small_ones():
    index = _patients(33)
    group = pd.Series([1] * 10 + [2] * 10 + [3] * 10 + [4] * 3, index=index, dtype="Int64")
    feature = pd.Series(
        np.r_[np.arange(10), np.arange(10) + 20, np.arange(10) + 40, [0, 1, 2]],
        index=index,
        dtype=float,
    )
    result = association(feature, group, "categorical")
    assert result["test"] == "Kruskal-Wallis" and result["n"] == 30 and result["groups"] == 3
    assert result["dropped_groups"] == [4]  # 3 patients < min_group_size
    assert result["p"] < 0.001 and result["effect"] > 0.8


def test_mann_whitney_sign_and_missing_values():
    index = _patients(12)
    group = pd.Series([1] * 6 + [2] * 6, index=index, dtype="Int64")
    feature = pd.Series([9, 8, 7, 9, 8, 7, 1, 2, 3, 1, 2, np.nan], index=index)
    result = association(feature, group, "categorical")
    assert result["test"] == "Mann-Whitney" and result["n"] == 11
    assert result["effect"] == pytest.approx(1.0)  # every value of group 1 is larger


def test_spearman_and_contingency_tests():
    index = _patients(40)
    age = pd.Series(np.arange(40, dtype=float), index=index)
    feature = pd.Series(np.arange(40, dtype=float) * 2, index=index)
    result = association(feature, age, "continuous")
    assert result["test"] == "Spearman" and result["effect"] == pytest.approx(1.0)

    multifocal = pd.Series([True] * 20 + [False] * 20, index=index)
    group = pd.Series([1] * 18 + [2] * 22, index=index, dtype="Int64")
    two_by_two = association(multifocal, group, "categorical", feature_type="categorical")
    assert two_by_two["test"] == "Fisher" and two_by_two["p"] < 0.001
    three = pd.Series([1] * 15 + [2] * 15 + [3] * 10, index=index, dtype="Int64")
    chi = association(multifocal, three, "categorical", feature_type="categorical")
    assert chi["test"] == "chi-square" and 0 < chi["effect"] <= 1
    with pytest.raises(ValueError, match="categorical feature"):
        association(multifocal, age, "continuous", feature_type="categorical")


def test_too_few_groups_gives_no_p_value():
    index = _patients(8)
    group = pd.Series([1] * 6 + [2] * 2, index=index, dtype="Int64")
    result = association(pd.Series(np.arange(8.0), index=index), group, "categorical")
    assert np.isnan(result["p"]) and result["dropped_groups"] == [2]


def test_fdr_bh_matches_hand_computation_and_skips_nan():
    q = fdr_bh([0.01, 0.04, 0.03, 0.005, np.nan])
    np.testing.assert_allclose(q[:4], [0.02, 0.04, 0.04, 0.02])
    assert np.isnan(q[4])


def test_association_table_covers_every_pair_with_q_values():
    index = _patients(30)
    rng = np.random.default_rng(0)
    features = pd.DataFrame(
        {"volume": rng.normal(size=30), "solidity": rng.normal(size=30)}, index=index
    )
    variables = pd.DataFrame(
        {"grade": pd.array([1, 2] * 15, dtype="Int64"), "age": rng.normal(50, 10, size=30)},
        index=index,
    )
    table = association_table(features, variables, {"grade": "categorical", "age": "continuous"})
    assert len(table) == 4
    assert set(table.test) == {"Mann-Whitney", "Spearman"}
    np.testing.assert_allclose(table.q, fdr_bh(table.p))
