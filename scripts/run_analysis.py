#!/usr/bin/env python3
"""Analyse which trial design features predict early termination.

Builds the analysis table from the cached API download, fits a leakage-free
model and a deliberately leaky one, and writes descriptive tables with the
confounds the headline numbers depend on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from ctgov.client import read_cache  # noqa: E402
from ctgov.features import (  # noqa: E402
    build_cohort,
    design_features,
    enrollment_leakage_evidence,
    leaky_features,
)
from ctgov.model import (  # noqa: E402
    classify_why_stopped,
    compare_feature_sets,
    permutation_top_features,
    stratified_rates,
    temporal_split,
    univariate_termination_rates,
)
from ctgov.parse import build_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "studies.jsonl.gz")
    ap.add_argument("--table", type=Path, default=ROOT / "data" / "trials.csv.gz")
    ap.add_argument("--outdir", type=Path, default=ROOT / "results")
    ap.add_argument("--split-year", type=int, default=2015)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    # --- build or load the flattened table -------------------------------
    if args.table.exists() and not args.rebuild:
        print(f"Loading flattened table {args.table}")
        df = pd.read_csv(args.table, low_memory=False, parse_dates=False)
    else:
        print(f"Flattening {args.raw} ...")
        df = build_table(read_cache(args.raw))
        args.table.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.table, index=False, compression="gzip")
        print(f"  wrote {args.table} ({args.table.stat().st_size / 1e6:.1f} MB)")

    for col in ("start_date", "primary_completion_date", "first_post_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")

    d = build_cohort(df)
    print(f"\nCohort: {len(d):,} interventional trials, "
          f"{int(d.terminated.sum()):,} terminated "
          f"({d.terminated.mean():.2%}), start years "
          f"{int(d.start_year.min())}-{int(d.start_year.max())}")

    # --- leakage evidence -------------------------------------------------
    print("\n[1] Is enrollment knowable at registration?")
    leak = enrollment_leakage_evidence(d)
    leak.to_csv(args.outdir / "leakage_evidence.csv", index=False)
    print(leak.to_string(index=False))

    # --- models -----------------------------------------------------------
    print(f"\n[2] Temporal split at {args.split_year}")
    X_design, X_leaky = design_features(d), leaky_features(d)
    tr, te = temporal_split(d, args.split_year)
    print(f"  train {len(tr):,} trials (<{args.split_year}), test {len(te):,} "
          f"(>={args.split_year})")
    print(f"  train termination rate {d.terminated.to_numpy()[tr].mean():.4f}, "
          f"test {d.terminated.to_numpy()[te].mean():.4f}")

    cmp_table, fits = compare_feature_sets(
        d, X_design, X_leaky, split_year=args.split_year, seed=args.seed
    )
    cmp_table.to_csv(args.outdir / "model_comparison.csv", index=False)
    print()
    print(cmp_table.to_string(index=False))

    # --- importance -------------------------------------------------------
    print("\n[3] Permutation importance, leakage-free model (held-out years)")
    imp = permutation_top_features(
        fits["design (leakage-free)"]["model"], X_design,
        d["terminated"].to_numpy(), te, seed=args.seed,
    )
    imp.to_csv(args.outdir / "permutation_importance.csv", index=False)
    print(imp.head(15).to_string(index=False))

    # --- descriptive ------------------------------------------------------
    print("\n[4] Termination rate by design feature")
    uni = {}
    for col in ("phase", "lead_sponsor_class", "primary_purpose", "allocation",
                "masking", "intervention_model"):
        t = univariate_termination_rates(d, col)
        uni[col] = t
        t.to_csv(args.outdir / f"rates_by_{col}.csv", index=False)
    for col in ("phase", "lead_sponsor_class"):
        print(f"\n  by {col}:")
        print(uni[col].to_string(index=False))

    print("\n[5] Confound check: sponsor class within phase")
    strat = stratified_rates(d, by="lead_sponsor_class", within="phase")
    strat.to_csv(args.outdir / "sponsor_within_phase.csv", index=False)
    print(strat.to_string(index=False))

    print("\n[6] Why terminated trials say they stopped")
    why = classify_why_stopped(d)
    why.to_csv(args.outdir / "why_stopped.csv", index=False)
    print(f"  {why.attrs['n_terminated_with_text']:,} terminated trials give a reason")
    print(why.to_string(index=False))

    summary = {
        "n_trials": int(len(d)),
        "why_stopped": why.to_dict(orient="records"),
        "n_terminated_with_text": int(why.attrs["n_terminated_with_text"]),
        "n_terminated": int(d.terminated.sum()),
        "termination_rate": float(d.terminated.mean()),
        "start_year_range": [int(d.start_year.min()), int(d.start_year.max())],
        "split_year": args.split_year,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "models": cmp_table.to_dict(orient="records"),
        "leakage_evidence": leak.to_dict(orient="records"),
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nwrote {args.outdir}")


if __name__ == "__main__":
    main()
