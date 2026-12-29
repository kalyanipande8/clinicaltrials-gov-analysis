# What predicts early trial termination — and the leak that makes it look easy

An analysis of **45,000 real trials** from the ClinicalTrials.gov API: which
design features predict that a trial stops early, and why the obvious way to
answer that question produces a number twice as good as the honest one.

The API is open, so this repository runs on genuinely real data. There is no
simulation anywhere in it.

```bash
pip install -r requirements.txt
python scripts/fetch_data.py          # real API, cached locally
python scripts/run_analysis.py        # analysis from the cached table
pytest -q
```

## Cohort

Interventional trials with a start date between **2008 and 2018** that have
reached a terminal status. The window closes in 2018 so trials have had time to
finish — including recent trials would label still-running studies as "not
terminated", which is censoring disguised as a label.

**45,000 trials, 5,068 terminated (11.26%).** Validation is a **temporal split
at 2015**: train on 25,807 trials starting before it, test on 19,193 starting
after. Not a random split, because registry practice and the therapeutic-area
mix drift over time, and because the deployment question is always about a trial
that has not started yet.

## 1. The leak

The obvious feature to reach for is enrollment. It is in every record, it is
numeric, and terminated trials enrolled far fewer patients. Here is why using
it is circular:

| Status | n | Reporting **ACTUAL** enrollment | Median enrollment |
|---|---:|---:|---:|
| Completed | 39,932 | **97.1%** | 60 |
| Terminated | 5,068 | **97.1%** | **19** |

**97% of records in both groups report enrollment as `ACTUAL`, not
`ESTIMATED`.** The field is not the planned sample size — it is the number
enrolled by the time the record was last updated. For a terminated trial that is
the number enrolled *before it stopped*. The 60-vs-19 gap is not a predictor of
termination; it is a description of it.

The same applies to realised duration and revised completion dates. So two
models were fitted on identical trials and an identical temporal split:

| Feature set | AUROC (95% CI) | Average precision (95% CI) | Lift over base rate | Brier |
|---|---|---|---:|---:|
| **Design only** (knowable at registration) | **0.707** (0.695–0.718) | **0.217** (0.204–0.232) | **1.96×** | 0.0933 |
| Design + post-hoc fields | 0.833 (0.824–0.842) | 0.486 (0.463–0.506) | 4.40× | 0.0749 |

**Leakage adds 0.126 AUROC and more than doubles average precision** (0.217 →
0.486). The confidence intervals do not come close to overlapping. A registry
analysis reporting 0.83 has not built a better model; it has read part of the
answer off the label.

The honest model is the first row: **average precision 0.217 against an 11.3%
base rate, roughly twice chance**. Real, useful for ranking a protocol portfolio,
and nowhere near good enough to decide the fate of an individual trial.
`tests/test_ctgov.py` pins the separation, because it is exactly what a refactor
breaks silently.

## 2. What actually predicts termination

Permutation importance on the held-out years, scored by average precision:

| Feature | Importance | sd |
|---|---:|---:|
| **Eligibility criteria length (characters)** | **0.0378** | 0.0037 |
| **Does not accept healthy volunteers** | **0.0240** | 0.0033 |
| Has a drug intervention | 0.0084 | 0.0013 |
| Maximum age not specified | 0.0069 | 0.0012 |
| **Number of sites** | **0.0068** | 0.0011 |
| Minimum age | 0.0043 | 0.0014 |
| Has a data monitoring committee | 0.0038 | 0.0013 |

The strongest signal by a factor of 1.6 is **how long the eligibility criteria
are**. Longer criteria mean a narrower, harder-to-find patient population. The
next is whether the trial needs patients rather than healthy volunteers, and the
fifth is site count. Every one of the top signals is about **recruitment
feasibility**, not about science, funding or sponsor sophistication.

### The free text agrees

4,528 terminated trials give a free-text reason. Keyword-matching them (crude,
overlapping categories, reported as a share of trials mentioning each theme):

| Reason | n | Share |
|---|---:|---:|
| **Recruitment / accrual** | **1,977** | **43.7%** |
| Funding / business | 643 | 14.2% |
| Safety | 334 | 7.4% |
| Efficacy / futility | 322 | 7.1% |
| Administrative / strategic | 215 | 4.7% |
| Investigator or site | 195 | 4.3% |
| COVID-19 | 154 | 3.4% |
| Product supply | 135 | 3.0% |

**Recruitment is cited three times more often than the next reason.** This is an
independent check, not a second look at the same data: the model learned from
structured design fields and never saw this text, and it arrived at recruitment
feasibility anyway. Trials mostly do not stop because the drug failed. They stop
because nobody came.

## 3. Termination rate by design feature

| Phase | n | Termination rate (95% CI) |
|---|---:|---|
| **Phase 1/2** | 1,599 | **20.3%** (18.4–22.4) |
| **Phase 2** | 6,361 | **19.0%** (18.0–19.9) |
| Early Phase 1 | 534 | 15.0% (12.2–18.3) |
| Phase 2/3 | 737 | 13.4% (11.2–16.1) |
| Phase 3 | 4,563 | 11.9% (11.0–12.9) |
| Phase 4 | 4,137 | 11.7% (10.7–12.7) |
| Phase 1 | 5,871 | 10.5% (9.7–11.3) |
| Not applicable | 21,198 | 8.1% (7.7–8.5) |

The peak is **Phase 2, not Phase 3** — nearly twice the Phase 1 rate. That
matches the shape of the problem: Phase 1 trials are small, single-site and
fast; Phase 2 is where a drug first has to show an efficacy signal in patients
who must be recruited to a narrow definition, and where the decision to stop is
cheapest to take.

### A confound that reverses

Raw sponsor rates run from NIH at 17.4% down to non-federal government at 5.4%,
with industry at 12.2%. Sponsor class is entangled with phase, so the raw
comparison is partly a phase comparison. Holding phase fixed:

| Phase | Industry | NIH | Other |
|---|---:|---:|---:|
| Phase 1 | **8.3%** | 17.1% | 15.2% |
| Phase 1/2 | **22.4%** | — | 20.3% |
| Phase 2 | 16.8% | 20.3% | — |

**The industry-vs-other gap changes sign between Phase 1 and Phase 1/2.**
Industry Phase 1 trials terminate at half the rate of academic ones; industry
Phase 1/2 trials terminate slightly *more* often. Whatever the raw sponsor
ranking is measuring, it is not a stable property of sponsors.

This is a confound check, not a causal analysis. It shows the difference does
not survive the most obvious competing explanation. It does not establish what
does cause it, and nothing here supports a causal reading.

## What's real vs synthetic

**All real.** Every number comes from the live ClinicalTrials.gov API v2. The
client paginates properly via `nextPageToken`, pauses between requests,
identifies itself with a generic descriptive User-Agent, backs off on 429/5xx,
and caches every page so the analysis reproduces without refetching.

`data/trials.csv.gz` (3.1 MB) is the flattened analysis table and **is
committed**, so results reproduce with no network access. The raw 88 MB JSONL
download is gitignored and regenerated by `scripts/fetch_data.py`.

**There is no ground truth here, and that is the main epistemic difference from
a simulation study.** Nothing validates the model against a known answer, so
every estimate is reported with a bootstrap interval and the confounds are
stated rather than adjusted away.

## Limitations

- **Registry data is self-reported and unevenly maintained.** Fields are missing
  non-randomly; completeness correlates with sponsor type. Missingness is kept
  as an explicit indicator rather than imputed away — `max_age_years_missing` is
  among the top predictors, which may be measuring record quality rather than
  trial design.
- **45,000 of 146,894 matching trials** were downloaded. The subset is whatever
  the API returned first and is not a random sample, so prevalences may not
  match the full registry.
- **"Terminated" is one failure mode.** Withdrawn trials (never enrolled) and
  trials that quietly stop updating are excluded, so this understates failure.
- **Keyword classification of free text is crude.** Categories overlap, counts
  do not sum to the total, and "recruitment" phrasing is likely more
  standardised than other reasons, which could inflate its share.
- **No causal claims.** Phase, sponsor, therapeutic area and complexity are
  mutually entangled. The stratified table probes one confound; many remain.

## Layout

```
src/ctgov/client.py       polite, paginating, caching API client
src/ctgov/parse.py        record flattening, with every field tagged
                          design / outcome / leaky
src/ctgov/features.py     the two feature sets and the leakage evidence table
src/ctgov/model.py        temporal split, bootstrap metrics, importance,
                          stratified rates, free-text classification
scripts/fetch_data.py     download from the real API into a local cache
scripts/run_analysis.py   run everything, write results/
data/trials.csv.gz        committed flattened table (raw JSONL is gitignored)
results/                  committed measured outputs
tests/                    20 tests, most guarding the leakage boundary
```

MIT licensed. ClinicalTrials.gov data is in the public domain; see their
[terms of service](https://clinicaltrials.gov/about-site/terms-conditions).
