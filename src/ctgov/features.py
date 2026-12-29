"""Cohort construction and the two feature sets that make the leakage visible.

Two models are fitted on the same trials:

``design``  Only fields fixed when the trial was registered: phase, sponsor
            class, masking, allocation, site count, arm count, eligibility
            breadth, therapeutic area, start year. This is the model that could
            actually be used — it answers "given this protocol, how likely is
            early termination".

``leaky``   The design features plus enrollment count and realised duration.
            These are revised after a trial stops, so the model is partly
            reading the answer off the label.

Reporting only the second is how registry analyses end up claiming implausible
accuracy. Reporting both, and the gap, is the point of this repository.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DESIGN_CATEGORICAL = [
    "phase", "allocation", "intervention_model", "primary_purpose", "masking",
    "lead_sponsor_class", "sex", "healthy_volunteers",
]

DESIGN_NUMERIC = [
    "phase_numeric", "n_masked_parties", "n_collaborators", "n_conditions",
    "n_arms", "n_interventions", "n_primary_outcomes", "n_secondary_outcomes",
    "min_age_years", "max_age_years", "eligibility_criteria_chars",
    "n_locations", "n_countries", "start_year",
]

DESIGN_BOOLEAN = [
    "has_dmc", "is_fda_regulated_drug", "is_multinational",
    "has_drug_intervention", "has_device_intervention", "has_biological_intervention",
]

LEAKY_NUMERIC = ["enrollment_count", "log_enrollment", "realised_duration_days"]


def build_cohort(df: pd.DataFrame, min_start_year: int = 2008,
                 max_start_year: int = 2018) -> pd.DataFrame:
    """Restrict to analysable interventional trials with an observed outcome."""
    d = df.copy()
    d = d[d["study_type"] == "INTERVENTIONAL"]
    d = d[d["overall_status"].isin(["COMPLETED", "TERMINATED"])]
    d = d[d["start_year"].between(min_start_year, max_start_year)]
    d = d[d["nct_id"].notna()].drop_duplicates(subset="nct_id")

    d["terminated"] = (d["overall_status"] == "TERMINATED").astype(int)
    d["realised_duration_days"] = [
        (pc - st).days if (pd.notna(pc) and pd.notna(st)) else np.nan
        for pc, st in zip(d["primary_completion_date"], d["start_date"])
    ]
    d["log_enrollment"] = np.log1p(d["enrollment_count"].clip(lower=0))
    return d.reset_index(drop=True)


def _prepare(d: pd.DataFrame, columns_cat, columns_num, columns_bool) -> pd.DataFrame:
    """One-hot categoricals, median-impute numerics, with missingness flagged.

    Missingness in a registry is informative — a record with no masking field is
    a less complete record, and completeness correlates with sponsor type. The
    indicator columns keep that signal instead of hiding it in a median.
    """
    parts = []
    for c in columns_cat:
        s = d[c].astype("object").where(d[c].notna(), "MISSING").astype(str)
        parts.append(pd.get_dummies(s, prefix=c, dtype=float))
    num = d[columns_num].astype(float)
    for c in columns_num:
        if num[c].isna().any():
            parts.append(num[[c]].isna().astype(float).rename(columns={c: f"{c}_missing"}))
    # A column that is entirely missing has a NaN median, so median imputation
    # alone leaves NaN behind. HistGradientBoosting tolerates that; logistic
    # regression does not, and the failure is a confusing error far from the
    # cause. The second fill makes the matrix finite either way, and the
    # ``_missing`` indicator above preserves the information.
    parts.append(num.fillna(num.median(numeric_only=True)).fillna(0.0))
    if columns_bool:
        b = d[columns_bool].apply(lambda s: s.map({True: 1.0, False: 0.0})).astype(float)
        for c in columns_bool:
            if b[c].isna().any():
                parts.append(b[[c]].isna().astype(float).rename(columns={c: f"{c}_missing"}))
        parts.append(b.fillna(0.0))
    X = pd.concat(parts, axis=1)
    return X.loc[:, ~X.columns.duplicated()]


def design_features(d: pd.DataFrame) -> pd.DataFrame:
    """Features knowable at registration. The honest model."""
    return _prepare(d, DESIGN_CATEGORICAL, DESIGN_NUMERIC, DESIGN_BOOLEAN)


def leaky_features(d: pd.DataFrame) -> pd.DataFrame:
    """Design features plus post-hoc fields, to quantify the leak."""
    return _prepare(
        d, DESIGN_CATEGORICAL, DESIGN_NUMERIC + LEAKY_NUMERIC, DESIGN_BOOLEAN
    )


def enrollment_leakage_evidence(d: pd.DataFrame) -> pd.DataFrame:
    """Direct evidence that enrollment is recorded after the fact.

    If ``enrollment_count`` were the planned sample size it would be unrelated
    to whether the trial later stopped. The table shows what it actually is.
    """
    rows = []
    for status, g in d.groupby("overall_status"):
        rows.append({
            "overall_status": status,
            "n": len(g),
            "pct_enrollment_type_actual": float(
                (g["enrollment_type"] == "ACTUAL").mean()
            ),
            "median_enrollment": float(g["enrollment_count"].median()),
            "median_realised_duration_days": float(g["realised_duration_days"].median()),
        })
    return pd.DataFrame(rows)
