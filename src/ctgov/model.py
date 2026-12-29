"""Models for early termination, with a temporal split and honest uncertainty.

Validation is **by start year**, not at random. Registry practice, reporting
requirements and the therapeutic-area mix all change over time, so a random
split lets the model see trials from the same year as the ones it is scored on.
A temporal split is also the only one that matches the deployment question,
which is always about a trial that has not started yet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def temporal_split(d: pd.DataFrame, split_year: int = 2015):
    train = d["start_year"] < split_year
    return np.flatnonzero(train), np.flatnonzero(~train)


def make_model(kind: str = "gbm", seed: int = 0):
    if kind == "gbm":
        return HistGradientBoostingClassifier(
            max_depth=4, max_iter=350, learning_rate=0.06,
            l2_regularization=1.0, random_state=seed,
        )
    if kind == "logistic":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000)),
        ])
    raise ValueError(f"unknown model {kind!r}")


def bootstrap_metric(y, p, fn, n_boot: int = 400, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate with a percentile bootstrap interval."""
    y, p = np.asarray(y), np.asarray(p)
    point = float(fn(y, p))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        draws.append(fn(y[i], p[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan)
    return point, float(lo), float(hi)


def evaluate(y, p, seed: int = 0) -> dict:
    auroc, auroc_lo, auroc_hi = bootstrap_metric(y, p, roc_auc_score, seed=seed)
    ap, ap_lo, ap_hi = bootstrap_metric(y, p, average_precision_score, seed=seed)
    return {
        "n": int(len(y)),
        "event_rate": float(np.mean(y)),
        "auroc": auroc, "auroc_lo": auroc_lo, "auroc_hi": auroc_hi,
        "average_precision": ap, "ap_lo": ap_lo, "ap_hi": ap_hi,
        # Lift over the base rate: average precision divided by prevalence.
        # On an 11% event rate an AP of 0.22 is twice chance, which a raw AP
        # does not make obvious.
        "ap_lift_over_base": ap / float(np.mean(y)),
        "brier": float(brier_score_loss(y, p)),
    }


def fit_evaluate(X: pd.DataFrame, y: np.ndarray, tr, te, kind="gbm", seed=0) -> dict:
    model = make_model(kind, seed).fit(X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    return {"model": model, "p_test": p, **evaluate(y[te], p, seed=seed)}


def compare_feature_sets(
    d: pd.DataFrame,
    X_design: pd.DataFrame,
    X_leaky: pd.DataFrame,
    split_year: int = 2015,
    kind: str = "gbm",
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """The honest model against the one that peeks."""
    y = d["terminated"].to_numpy()
    tr, te = temporal_split(d, split_year)
    out, rows = {}, []
    for name, X in (("design (leakage-free)", X_design), ("design + post-hoc fields", X_leaky)):
        res = fit_evaluate(X, y, tr, te, kind=kind, seed=seed)
        out[name] = res
        rows.append({"feature_set": name, **{k: v for k, v in res.items()
                                             if k not in ("model", "p_test")}})
    return pd.DataFrame(rows), out


def permutation_top_features(
    model, X: pd.DataFrame, y: np.ndarray, te, n_repeats: int = 8, seed: int = 0, top: int = 20
) -> pd.DataFrame:
    """Permutation importance on the held-out years, scored by average precision.

    Permutation importance rather than a split-based measure, because one-hot
    columns with few positives inflate impurity-style importances. Scored on the
    test years so it reflects what generalised.
    """
    r = permutation_importance(
        model, X.iloc[te], y[te], n_repeats=n_repeats, random_state=seed,
        scoring="average_precision", n_jobs=-1,
    )
    return (
        pd.DataFrame({
            "feature": X.columns,
            "importance_mean": r.importances_mean,
            "importance_sd": r.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .head(top)
        .reset_index(drop=True)
    )


def univariate_termination_rates(d: pd.DataFrame, column: str, min_n: int = 150) -> pd.DataFrame:
    """Termination rate by level of one design variable, with Wilson intervals.

    The descriptive counterpart to the model. A model that discriminates weakly
    can still sit on top of large, real differences between groups, and those
    differences are what a reader can act on.
    """
    rows = []
    for level, g in d.groupby(d[column].astype("object").where(d[column].notna(), "MISSING")):
        if len(g) < min_n:
            continue
        k, n = int(g["terminated"].sum()), len(g)
        lo, hi = _wilson(k, n)
        rows.append({
            column: level, "n": n, "terminated": k,
            "termination_rate": k / n, "ci_low": lo, "ci_high": hi,
        })
    return pd.DataFrame(rows).sort_values("termination_rate", ascending=False).reset_index(drop=True)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0, centre - half)), float(min(1, centre + half)))


def stratified_rates(d: pd.DataFrame, by: str, within: str, min_n: int = 100) -> pd.DataFrame:
    """Termination rate by ``by``, held within levels of ``within``.

    The confound check. Sponsor class is entangled with phase and therapeutic
    area, so a raw sponsor difference may be a phase difference wearing a
    sponsor label. This does not resolve confounding — it shows whether the
    difference survives the most obvious competing explanation.
    """
    rows = []
    for wlevel, g in d.groupby(d[within].astype("object").where(d[within].notna(), "MISSING")):
        if len(g) < min_n:
            continue
        for blevel, gg in g.groupby(g[by].astype("object").where(g[by].notna(), "MISSING")):
            if len(gg) < min_n:
                continue
            k, n = int(gg["terminated"].sum()), len(gg)
            lo, hi = _wilson(k, n)
            rows.append({
                within: wlevel, by: blevel, "n": n,
                "termination_rate": k / n, "ci_low": lo, "ci_high": hi,
            })
    return pd.DataFrame(rows)


WHY_STOPPED_PATTERNS = [
    ("recruitment", r"accru|enroll|recruit|participa|subject|slow|insufficient number"),
    ("funding", r"fund|budget|financ|sponsor decision|business|resource"),
    ("efficacy_futility", r"futil|lack of efficac|no benefit|efficacy|interim analys"),
    ("safety", r"safety|adverse|toxic|death|risk|dsmb|dmc"),
    ("investigator_site", r"investigator|site clos|pi left|staff|personnel"),
    ("product_supply", r"drug supply|manufactur|product|device|supply"),
    ("administrative", r"administrat|strateg|priorit|terminated by|company"),
    ("covid", r"covid|pandemic|sars-cov"),
]


def classify_why_stopped(d: pd.DataFrame) -> pd.DataFrame:
    """Categorise the free-text reason terminated trials give for stopping.

    Keyword matching, not a model: the categories overlap and a trial can match
    several, so counts sum to more than the total and are reported as the share
    of terminated trials mentioning each theme. Crude, and stated as such — but
    it is real text from real records, and it is the independent check on
    whether the model's top predictor is picking up something meaningful.
    """
    import re

    term = d[(d["terminated"] == 1) & d["why_stopped"].notna()].copy()
    text = term["why_stopped"].astype(str).str.lower()
    rows = []
    for name, pattern in WHY_STOPPED_PATTERNS:
        hits = text.str.contains(pattern, regex=True, na=False)
        rows.append({
            "reason": name,
            "n_matching": int(hits.sum()),
            "share_of_terminated_with_text": float(hits.mean()),
        })
    out = pd.DataFrame(rows).sort_values("n_matching", ascending=False).reset_index(drop=True)
    out.attrs["n_terminated_with_text"] = len(term)
    return out
