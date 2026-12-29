"""A polite client for the ClinicalTrials.gov API v2.

The API is open — no key, no credentialing — so this repository runs on real
data. Being open is not permission to hammer it, so the client:

- requests one page at a time and follows ``nextPageToken`` rather than guessing
  offsets,
- pauses between requests,
- identifies itself with a generic descriptive User-Agent,
- retries with exponential backoff on 429 and 5xx, and
- caches every page to disk, so re-running the analysis costs no requests at
  all. The cache is what makes the results reproducible; an analysis that
  silently refetches is an analysis whose inputs changed under it.
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterator

API = "https://clinicaltrials.gov/api/v2/studies"

USER_AGENT = "clinicaltrials-gov-analysis/0.1 (research; +https://github.com/)"

MODULES = [
    "protocolSection.identificationModule",
    "protocolSection.statusModule",
    "protocolSection.designModule",
    "protocolSection.sponsorCollaboratorsModule",
    "protocolSection.conditionsModule",
    "protocolSection.eligibilityModule",
    "protocolSection.armsInterventionsModule",
    "protocolSection.outcomesModule",
    "protocolSection.contactsLocationsModule",
    "protocolSection.oversightModule",
    "derivedSection.miscInfoModule",
]


def _get(url: str, max_retries: int = 5, timeout: int = 90) -> dict:
    delay = 2.0
    last: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(delay)
                delay *= 2
                continue
            raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"giving up on {url}") from last


def iter_studies(
    filter_advanced: str,
    page_size: int = 1000,
    max_studies: int | None = None,
    pause: float = 0.34,
    verbose: bool = True,
) -> Iterator[dict]:
    """Yield study records matching an Essie advanced filter expression."""
    token = None
    fetched = 0
    page = 0
    while True:
        params = {
            "pageSize": str(page_size),
            "filter.advanced": filter_advanced,
            "fields": ",".join(MODULES),
            "countTotal": "true" if page == 0 else "false",
        }
        if token:
            params["pageToken"] = token
        payload = _get(f"{API}?{urllib.parse.urlencode(params)}")

        if page == 0 and verbose and "totalCount" in payload:
            print(f"  API reports {payload['totalCount']:,} matching studies")

        studies = payload.get("studies", [])
        if not studies:
            return
        for s in studies:
            yield s
            fetched += 1
            if max_studies is not None and fetched >= max_studies:
                return

        token = payload.get("nextPageToken")
        page += 1
        if verbose:
            print(f"  page {page}: {fetched:,} studies", flush=True)
        if not token:
            return
        time.sleep(pause)


def download_to_cache(
    filter_advanced: str,
    cache_path: str | Path,
    max_studies: int | None = None,
    page_size: int = 1000,
    force: bool = False,
) -> Path:
    """Fetch to a gzipped JSONL cache, skipping the download if it exists."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        print(f"  using cached {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)")
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".partial")
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for s in iter_studies(filter_advanced, page_size=page_size, max_studies=max_studies):
            f.write(json.dumps(s, separators=(",", ":")) + "\n")
            n += 1
    tmp.replace(cache_path)
    print(f"  wrote {n:,} studies to {cache_path}")
    return cache_path


def read_cache(cache_path: str | Path) -> Iterator[dict]:
    with gzip.open(cache_path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)
