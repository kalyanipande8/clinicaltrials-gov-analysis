#!/usr/bin/env python3
"""Download the study set from the real ClinicalTrials.gov API into a local cache.

Interventional trials with a start date in a closed window, restricted to
studies that have reached a terminal status (completed or terminated), so that
the outcome is observed rather than pending.

The window ends well before the present so that trials have had time to finish:
including recent trials would label still-running studies as "not terminated",
which is a censoring problem dressed up as a classification label.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ctgov.client import download_to_cache  # noqa: E402

FILTER = (
    "AREA[StudyType]INTERVENTIONAL AND "
    "AREA[StartDate]RANGE[2008-01-01,2018-12-31] AND "
    "(AREA[OverallStatus]COMPLETED OR AREA[OverallStatus]TERMINATED)"
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "studies.jsonl.gz")
    ap.add_argument("--max-studies", type=int, default=None)
    ap.add_argument("--page-size", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    print("Fetching from the real ClinicalTrials.gov API v2")
    print(f"  filter: {FILTER}")
    download_to_cache(
        FILTER, args.out, max_studies=args.max_studies,
        page_size=args.page_size, force=args.force,
    )


if __name__ == "__main__":
    main()
