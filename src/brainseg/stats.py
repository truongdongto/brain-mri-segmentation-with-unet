"""Statistics for Phase 7: measurement agreement and association tests.

- `icc`: intraclass correlation ICC(2,1), two-way random effects, absolute agreement, single
  measurement (Shrout & Fleiss, 1979). Unlike a correlation, it drops when one method measures
  systematically more than the other.
- `bland_altman`: mean difference (bias) and 95% limits of agreement, in the measurement's units
  or relative to the mean of the two measurements (%).
- `association`: one planned test between a tumour feature and a patient variable, with an
  effect size. Patients with a missing value are left out, and categories smaller than
  `min_group_size` are dropped (decide merges before testing, in the notebook).
- `association_table`: every feature x variable pair, with Benjamini-Hochberg q-values over the
  whole family of tests (`fdr_bh`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats

VARIABLE_TYPES = ("categorical", "continuous")


def icc(ratings: np.ndarray) -> float:
    """ICC(2,1) of an (n subjects, k methods) array, e.g. columns ground truth and prediction."""
    y = np.asarray(ratings, dtype=float)
    if y.ndim != 2 or y.shape[0] < 2 or y.shape[1] < 2:
        raise ValueError(f"Expected at least 2 subjects x 2 methods, got shape {y.shape}")
    if np.isnan(y).any():
        raise ValueError("Missing ratings: drop those subjects first")
    n, k = y.shape
    grand = y.mean()
    ss_subjects = k * ((y.mean(axis=1) - grand) ** 2).sum()
    ss_methods = n * ((y.mean(axis=0) - grand) ** 2).sum()
    ss_error = ((y - grand) ** 2).sum() - ss_subjects - ss_methods
    ms_subjects = ss_subjects / (n - 1)
    ms_methods = ss_methods / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denominator = ms_subjects + (k - 1) * ms_error + k * (ms_methods - ms_error) / n
    return float((ms_subjects - ms_error) / denominator)


def bland_altman(
    reference: Iterable[float], measured: Iterable[float], relative: bool = False
) -> dict[str, float]:
    """Bias and 95% limits of agreement of `measured` against `reference`.

    With `relative`, each difference is divided by the mean of the two measurements and given
    in %, which suits sizes that vary a lot between patients (tumour volume varies 45x).
    """
    reference = np.asarray(list(reference), dtype=float)
    measured = np.asarray(list(measured), dtype=float)
    if reference.shape != measured.shape or reference.ndim != 1:
        raise ValueError("reference and measured must be 1D and of the same length")
    difference = measured - reference
    if relative:
        difference = 100 * difference / ((measured + reference) / 2)
    bias, sd = difference.mean(), difference.std(ddof=1)
    return {
        "n": len(difference),
        "bias": float(bias),
        "sd": float(sd),
        "loa_low": float(bias - 1.96 * sd),
        "loa_high": float(bias + 1.96 * sd),
    }


def _result(test, data, statistic=np.nan, p=np.nan, effect=np.nan, effect_name="", dropped=()):
    return {
        "test": test,
        "n": len(data),
        "groups": int(data.variable.nunique()) if test != "Spearman" else np.nan,
        "dropped_groups": list(dropped),
        "statistic": float(statistic),
        "p": float(p),
        "effect": float(effect),
        "effect_name": effect_name,
    }


def association(
    feature: pd.Series,
    variable: pd.Series,
    variable_type: str = "categorical",
    feature_type: str = "continuous",
    min_group_size: int = 5,
) -> dict:
    """Test one feature against one variable (both indexed by patient).

    - continuous feature x categorical variable: Kruskal-Wallis (3+ groups), effect
      epsilon-squared = H / (n - 1); or Mann-Whitney (2 groups), effect rank-biserial
      correlation, > 0 when the group with the lower code has the larger values.
    - continuous feature x continuous variable: Spearman, effect rho.
    - categorical feature (e.g. multifocal yes/no) x categorical variable: Fisher's exact test
      for a 2 x 2 table, chi-square otherwise; effect Cramér's V.
    Returns test, n, groups, dropped_groups, statistic, p, effect and effect_name; p is NaN when
    fewer than two groups remain.
    """
    if variable_type not in VARIABLE_TYPES or feature_type not in VARIABLE_TYPES:
        raise ValueError(f"Types must be one of {VARIABLE_TYPES}")
    data = pd.concat({"feature": feature, "variable": variable}, axis=1, join="inner").dropna()

    if variable_type == "continuous":
        if feature_type != "continuous":
            raise ValueError("A categorical feature needs a categorical variable")
        rho, p = stats.spearmanr(data.feature, data.variable)
        return _result("Spearman", data, rho, p, rho, "rho")

    counts = data.variable.value_counts()
    dropped = sorted(counts[counts < min_group_size].index.tolist())
    data = data[~data.variable.isin(dropped)]
    if data.variable.nunique() < 2:
        return _result("none (fewer than 2 groups)", data, dropped=dropped)

    if feature_type == "categorical":
        table = pd.crosstab(data.feature, data.variable)
        if table.shape[0] < 2:
            return _result("none (feature constant)", data, dropped=dropped)
        chi2 = stats.chi2_contingency(table, correction=False)[0]
        cramers_v = np.sqrt(chi2 / (len(data) * (min(table.shape) - 1)))
        if table.shape == (2, 2):
            statistic, p = stats.fisher_exact(table)
            return _result("Fisher", data, statistic, p, cramers_v, "Cramér's V", dropped)
        _, p, _, _ = stats.chi2_contingency(table)
        return _result("chi-square", data, chi2, p, cramers_v, "Cramér's V", dropped)

    groups = [group.feature.to_numpy() for _, group in data.groupby("variable")]
    if len(groups) == 2:
        u, p = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
        effect = 2 * u / (len(groups[0]) * len(groups[1])) - 1
        return _result("Mann-Whitney", data, u, p, effect, "rank-biserial", dropped)
    h, p = stats.kruskal(*groups)
    return _result("Kruskal-Wallis", data, h, p, h / (len(data) - 1), "epsilon²", dropped)


def fdr_bh(p_values: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaN p-values (tests that could not run) stay NaN."""
    p = np.asarray(list(p_values), dtype=float)
    q = np.full_like(p, np.nan)
    tested = ~np.isnan(p)
    if tested.any():
        q[tested] = stats.false_discovery_control(p[tested], method="bh")
    return q


def association_table(
    features: pd.DataFrame,
    variables: pd.DataFrame,
    variable_types: Mapping[str, str],
    feature_types: Mapping[str, str] | None = None,
    min_group_size: int = 5,
) -> pd.DataFrame:
    """Every feature (column of `features`) against every variable in `variable_types`.

    Both tables are indexed by patient_id. Features default to "continuous". Adds `q`, the
    Benjamini-Hochberg adjustment over all tests in the table.
    """
    rows = []
    for feature in features.columns:
        feature_type = (feature_types or {}).get(feature, "continuous")
        for variable, variable_type in variable_types.items():
            result = association(
                features[feature],
                variables[variable],
                variable_type,
                feature_type,
                min_group_size,
            )
            rows.append({"feature": feature, "variable": variable, **result})
    table = pd.DataFrame(rows)
    table["q"] = fdr_bh(table.p)
    return table
