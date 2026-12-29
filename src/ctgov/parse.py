"""Flatten study records into an analysis table, separating design from outcome.

The central analytical problem in predicting trial termination from registry
data is **leakage**, and it is easy to miss.

When a trial is terminated, its registry record is updated. ``enrollmentInfo``
flips from the planned number (``ESTIMATED``) to the number actually enrolled
before stopping (``ACTUAL``), which is small precisely *because* the trial
stopped. Completion dates are revised. A model fed those fields will predict
termination superbly and have learned nothing except that terminated trials
have terminated.

Every field here is therefore tagged with when it is knowable:

- ``design``   fixed at registration, safe to use as a predictor
- ``outcome``  the label or a direct consequence of it
- ``leaky``    present at registration in principle, but systematically revised
               after termination — usable only under the restriction described
               in ``features.py``
"""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

PHASE_ORDER = {
    "EARLY_PHASE1": 0.5, "PHASE1": 1.0, "PHASE1, PHASE2": 1.5, "PHASE2": 2.0,
    "PHASE2, PHASE3": 2.5, "PHASE3": 3.0, "PHASE4": 4.0, "NA": float("nan"),
}


def _g(d: dict, *path, default=None):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        parts = s.split("-")
        if len(parts) == 1:
            return date(int(parts[0]), 7, 1)
        if len(parts) == 2:
            return date(int(parts[0]), int(parts[1]), 15)
        return date(int(parts[0]), int(parts[1]), int(parts[2]))
    except (ValueError, TypeError):
        return None


_AGE_RE = re.compile(r"(\d+)\s*(year|month|week|day|hour|minute)", re.I)
_AGE_SCALE = {"year": 1.0, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365,
              "hour": 1 / 8760, "minute": 1 / 525600}


def _age_years(s: str | None) -> float | None:
    if not s:
        return None
    m = _AGE_RE.search(s)
    if not m:
        return None
    return float(m.group(1)) * _AGE_SCALE[m.group(2).lower()]


def flatten(study: dict) -> dict:
    ps = study.get("protocolSection", {})
    ident = ps.get("identificationModule", {})
    status = ps.get("statusModule", {})
    design = ps.get("designModule", {})
    sponsor = ps.get("sponsorCollaboratorsModule", {})
    cond = ps.get("conditionsModule", {})
    elig = ps.get("eligibilityModule", {})
    arms = ps.get("armsInterventionsModule", {})
    outcomes = ps.get("outcomesModule", {})
    locs = ps.get("contactsLocationsModule", {})
    oversight = ps.get("oversightModule", {})

    phases = design.get("phases") or []
    phase_label = ", ".join(phases) if phases else "NA"

    start = _parse_date(_g(status, "startDateStruct", "date"))
    primary_completion = _parse_date(_g(status, "primaryCompletionDateStruct", "date"))
    first_post = _parse_date(_g(status, "studyFirstPostDateStruct", "date"))

    planned_days = None
    if start and primary_completion:
        planned_days = (primary_completion - start).days

    interventions = arms.get("interventions") or []
    itypes = {i.get("type") for i in interventions if i.get("type")}

    locations = locs.get("locations") or []
    countries = {loc.get("country") for loc in locations if loc.get("country")}

    return {
        # --- identity -----------------------------------------------------
        "nct_id": ident.get("nctId"),
        # --- outcome ------------------------------------------------------
        "overall_status": status.get("overallStatus"),
        "why_stopped": status.get("whyStopped"),
        # --- design (knowable at registration) ----------------------------
        "study_type": design.get("studyType"),
        "phase": phase_label,
        "phase_numeric": PHASE_ORDER.get(phase_label, float("nan")),
        "allocation": _g(design, "designInfo", "allocation"),
        "intervention_model": _g(design, "designInfo", "interventionModel"),
        "primary_purpose": _g(design, "designInfo", "primaryPurpose"),
        "masking": _g(design, "designInfo", "maskingInfo", "masking"),
        "n_masked_parties": len(_g(design, "designInfo", "maskingInfo", "whoMasked", default=[]) or []),
        "lead_sponsor_class": _g(sponsor, "leadSponsor", "class"),
        "lead_sponsor_name": _g(sponsor, "leadSponsor", "name"),
        "n_collaborators": len(sponsor.get("collaborators") or []),
        "has_dmc": _g(oversight, "oversightHasDmc"),
        "is_fda_regulated_drug": _g(oversight, "isFdaRegulatedDrug"),
        "n_conditions": len(cond.get("conditions") or []),
        "conditions": "; ".join((cond.get("conditions") or [])[:5]),
        "n_arms": len(arms.get("armGroups") or []),
        "n_interventions": len(interventions),
        "intervention_types": "; ".join(sorted(t for t in itypes if t)),
        "has_drug_intervention": "DRUG" in itypes,
        "has_device_intervention": "DEVICE" in itypes,
        "has_biological_intervention": "BIOLOGICAL" in itypes,
        "n_primary_outcomes": len(outcomes.get("primaryOutcomes") or []),
        "n_secondary_outcomes": len(outcomes.get("secondaryOutcomes") or []),
        "healthy_volunteers": elig.get("healthyVolunteers"),
        "sex": elig.get("sex"),
        "min_age_years": _age_years(elig.get("minimumAge")),
        "max_age_years": _age_years(elig.get("maximumAge")),
        "eligibility_criteria_chars": len(elig.get("eligibilityCriteria") or ""),
        "n_locations": len(locations),
        "n_countries": len(countries),
        "is_multinational": len(countries) > 1,
        "start_date": start,
        "start_year": start.year if start else None,
        "first_post_date": first_post,
        "planned_duration_days": planned_days,
        # --- leaky (revised after termination) ----------------------------
        "enrollment_count": _g(design, "enrollmentInfo", "count"),
        "enrollment_type": _g(design, "enrollmentInfo", "type"),
        "primary_completion_date": primary_completion,
        "primary_completion_type": _g(status, "primaryCompletionDateStruct", "type"),
    }


FIELD_ROLES = {
    "outcome": ["overall_status", "why_stopped"],
    "leaky": [
        "enrollment_count", "enrollment_type",
        "primary_completion_date", "primary_completion_type",
        "planned_duration_days",
    ],
}


def build_table(studies) -> pd.DataFrame:
    return pd.DataFrame([flatten(s) for s in studies])
