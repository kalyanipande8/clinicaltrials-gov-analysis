"""Tests for parsing, cohort construction, leakage separation, and metrics.

Most of these guard the leakage boundary. The analysis is only meaningful if
post-hoc fields stay out of the design feature matrix, and that is exactly the
kind of thing a refactor breaks silently.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ctgov.features import (  # noqa: E402
    DESIGN_CATEGORICAL,
    DESIGN_NUMERIC,
    LEAKY_NUMERIC,
    build_cohort,
    design_features,
    leaky_features,
)
from ctgov.model import _wilson, evaluate, temporal_split, univariate_termination_rates  # noqa: E402
from ctgov.parse import _age_years, _parse_date, flatten  # noqa: E402


# --- parsing ----------------------------------------------------------------


def test_partial_dates_are_parsed_to_a_usable_day():
    """Registry dates are often year-month only; they must not become NaT."""
    assert _parse_date("2015") == date(2015, 7, 1)
    assert _parse_date("2015-03") == date(2015, 3, 15)
    assert _parse_date("2015-03-09") == date(2015, 3, 9)
    assert _parse_date(None) is None
    assert _parse_date("garbage") is None


@pytest.mark.parametrize(
    "text,expected",
    [("18 Years", 18.0), ("6 Months", 0.5), ("2 Weeks", 2 / 52), (None, None)],
)
def test_age_strings_convert_to_years(text, expected):
    got = _age_years(text)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected, rel=1e-6)


def test_flatten_survives_a_nearly_empty_record():
    """Real API records omit whole modules; parsing must not raise."""
    row = flatten({"protocolSection": {"identificationModule": {"nctId": "NCT1"}}})
    assert row["nct_id"] == "NCT1"
    assert row["n_arms"] == 0
    assert row["phase"] == "NA"


def test_flatten_reads_a_full_record():
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT2"},
            "statusModule": {
                "overallStatus": "TERMINATED",
                "whyStopped": "Slow accrual",
                "startDateStruct": {"date": "2012-05"},
                "primaryCompletionDateStruct": {"date": "2013-05", "type": "ACTUAL"},
            },
            "designModule": {
                "studyType": "INTERVENTIONAL",
                "phases": ["PHASE2"],
                "designInfo": {"allocation": "RANDOMIZED",
                               "maskingInfo": {"masking": "DOUBLE",
                                               "whoMasked": ["PARTICIPANT", "INVESTIGATOR"]}},
                "enrollmentInfo": {"count": 12, "type": "ACTUAL"},
            },
            "sponsorCollaboratorsModule": {"leadSponsor": {"class": "INDUSTRY"}},
            "contactsLocationsModule": {
                "locations": [{"country": "United States"}, {"country": "Canada"}]
            },
        }
    }
    r = flatten(study)
    assert r["overall_status"] == "TERMINATED"
    assert r["phase_numeric"] == 2.0
    assert r["n_masked_parties"] == 2
    assert r["n_countries"] == 2 and r["is_multinational"]
    assert r["enrollment_type"] == "ACTUAL"


# --- cohort -----------------------------------------------------------------


def _toy_cohort(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "nct_id": [f"NCT{i:05d}" for i in range(n)],
        "study_type": "INTERVENTIONAL",
        "overall_status": rng.choice(["COMPLETED", "TERMINATED"], n, p=[0.88, 0.12]),
        "start_year": rng.integers(2008, 2019, n),
        "start_date": pd.to_datetime("2012-01-01"),
        "primary_completion_date": pd.to_datetime("2013-01-01"),
        "enrollment_count": rng.integers(5, 400, n).astype(float),
        "phase": rng.choice(["PHASE1", "PHASE2", "PHASE3"], n),
        "allocation": "RANDOMIZED", "intervention_model": "PARALLEL",
        "primary_purpose": "TREATMENT", "masking": "NONE",
        "lead_sponsor_class": rng.choice(["INDUSTRY", "OTHER"], n),
        "sex": "ALL", "healthy_volunteers": False,
        "phase_numeric": 2.0, "n_masked_parties": 0, "n_collaborators": 0,
        "n_conditions": 1, "n_arms": 2, "n_interventions": 1,
        "n_primary_outcomes": 1, "n_secondary_outcomes": 2,
        "min_age_years": 18.0, "max_age_years": np.nan,
        "eligibility_criteria_chars": rng.integers(200, 5000, n).astype(float),
        "n_locations": rng.integers(1, 30, n), "n_countries": 1,
        "has_dmc": True, "is_fda_regulated_drug": True, "is_multinational": False,
        "has_drug_intervention": True, "has_device_intervention": False,
        "has_biological_intervention": False,
    })


def test_cohort_keeps_only_terminal_interventional_trials():
    d = _toy_cohort()
    d.loc[d.index[:10], "overall_status"] = "RECRUITING"
    d.loc[d.index[10:20], "study_type"] = "OBSERVATIONAL"
    c = build_cohort(d)
    assert set(c["overall_status"]) <= {"COMPLETED", "TERMINATED"}
    assert set(c["study_type"]) == {"INTERVENTIONAL"}
    assert len(c) <= len(d) - 20


def test_cohort_deduplicates_by_nct_id():
    d = _toy_cohort(50)
    doubled = pd.concat([d, d], ignore_index=True)
    assert len(build_cohort(doubled)) == len(build_cohort(d))


def test_terminated_flag_matches_status():
    c = build_cohort(_toy_cohort())
    assert ((c["overall_status"] == "TERMINATED") == (c["terminated"] == 1)).all()


# --- the leakage boundary ---------------------------------------------------


def test_design_features_exclude_every_post_hoc_field():
    """The central guard. If this fails, the headline comparison is meaningless."""
    c = build_cohort(_toy_cohort())
    cols = design_features(c).columns
    for leaky in LEAKY_NUMERIC + ["enrollment_count", "realised_duration_days"]:
        assert not any(col.startswith(leaky) for col in cols), f"{leaky} leaked into design"


def test_design_features_exclude_the_label_and_its_text():
    c = build_cohort(_toy_cohort())
    cols = set(design_features(c).columns)
    for forbidden in ("terminated", "overall_status", "why_stopped"):
        assert not any(forbidden in col for col in cols)


def test_leaky_features_are_a_strict_superset_of_design_features():
    c = build_cohort(_toy_cohort())
    design, leaky = design_features(c), leaky_features(c)
    assert set(design.columns) < set(leaky.columns)
    assert any("enrollment" in col for col in leaky.columns)


def test_feature_matrix_is_finite_and_numeric():
    c = build_cohort(_toy_cohort())
    X = design_features(c)
    assert X.shape[0] == len(c)
    assert np.isfinite(X.to_numpy(dtype=float)).all()


def test_missingness_is_kept_as_a_signal_not_silently_imputed():
    """max_age_years is all-NaN in the toy cohort; the indicator must survive."""
    c = build_cohort(_toy_cohort())
    assert "max_age_years_missing" in design_features(c).columns


# --- splitting and metrics --------------------------------------------------


def test_temporal_split_has_no_year_overlap():
    c = build_cohort(_toy_cohort(400))
    tr, te = temporal_split(c, 2015)
    assert c["start_year"].to_numpy()[tr].max() < 2015
    assert c["start_year"].to_numpy()[te].min() >= 2015
    assert len(set(tr) & set(te)) == 0


def test_ap_lift_is_one_for_a_useless_score():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.11, 4000)
    p = rng.random(4000)
    res = evaluate(y, p)
    assert res["ap_lift_over_base"] == pytest.approx(1.0, abs=0.2)
    assert res["auroc"] == pytest.approx(0.5, abs=0.05)


def test_wilson_interval_brackets_the_point_estimate():
    lo, hi = _wilson(11, 100)
    assert lo < 0.11 < hi
    assert 0 <= lo and hi <= 1


def test_wilson_interval_narrows_with_sample_size():
    small = _wilson(11, 100)
    large = _wilson(1100, 10000)
    assert (large[1] - large[0]) < (small[1] - small[0])


def test_univariate_rates_sum_to_the_cohort_when_no_level_is_dropped():
    c = build_cohort(_toy_cohort(600))
    t = univariate_termination_rates(c, "phase", min_n=1)
    assert t["n"].sum() == len(c)
    assert t["terminated"].sum() == c["terminated"].sum()
