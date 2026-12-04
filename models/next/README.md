# Model 2: Next Move Probability

The separate-match milestone is documented in [FROZEN.md](FROZEN.md):
train/save, held-out evaluation, and inference without target fitting.
The original single-match command and reference results below remain
compatible. Raw-video requirements and the first detector smoke test are
in [VIDEO_INPUTS.md](VIDEO_INPUTS.md). Real unseen-match accuracy is still
unverified because the required additional annotated CSVs are unavailable.

Kevin's model predicts the next event class and whether the current team
or its opponent performs it. All 24 `class|same/other` outcomes come from
the shared contract. Features use only the current event's class and
attacking-direction-normalized `x_m`:

- `def`: below -17.5 m; `att`: above 17.5 m; `mid`: both boundaries included.
- `unk`: position is missing. No position is inferred from later events.
- Labels join adjacent events within a half. Neither half's terminal
  event has a label, but both still receive predictions.

The Laplace-smoothed overall prior is `(count + 1) / (pairs + 24)`.
Conditional counts blend toward that prior with
`(state_count + alpha * prior) / (state_total + alpha)`.
Unseen states return the prior exactly.

## Run

From the repository root, after installing `requirements.txt` in a Python
3.11+ environment (PowerShell example):

```powershell
.\.venv\Scripts\Activate.ps1
New-Item -ItemType Directory -Path jobs/model-next -Force
Copy-Item data/shared/events.csv jobs/model-next/events.csv
python -m models.next jobs/model-next
python -m pytest -q -rs
```

The command validates input and predictions with `contracts/`, then writes:

- `predictions/next.json`: one entry per event, in input order, using the
  class/third model. First-half entries have `in_sample: true`; second-half
  entries have `false`. JSON floats retain full precision.
- `predictions/next_report.json`: split sizes, selected alphas, validation
  losses, second-half metrics and all 24 outcome counts and top-1 hit rates
  for each approach. Zero-support rates are `null`.

Both files use temporary files in the destination directory followed by
atomic replacement. Invalid input or write failures exit nonzero with an
actionable message. Tuning requires at least three first-half events.
A job with no labeled second-half pairs still produces predictions, with
unavailable evaluation metrics represented by `null`.

## Real match results

Recomputed from committed `data/shared/events.csv`, SoccerTrack v2 match
117092, rather than the synthetic test fixture. CSV SHA-256:
`f85fa3447e02b197702559439d32dd3d0814358173c53cab2d7eb184560803dd`.

There are 2,085 events: 1,029 in half 1 and 1,056 in half 2. The 1,028
first-half pairs split chronologically into 719 tuning-training and 309
validation pairs. Each conditional approach independently chooses alpha
from `[1, 3, 10, 30, 100]` by validation log loss, with ties choosing the
smaller alpha. Both select **10**, then refit on all 1,028 first-half pairs.
The overall-frequency baseline uses the smoothed prior directly.

All metrics below use the same **1,055 second-half pairs**. Log loss uses
natural logs. Top-k accuracy measures the joint class/team outcome;
probability ties follow shared class order, then `same` before `other`.

| Approach | Alpha | Log loss | Top-1 accuracy | Top-3 accuracy |
| --- | ---: | ---: | ---: | ---: |
| Overall frequencies | n/a | 1.829298570354 | 36.3033% | 77.0616% |
| Current class | 10 | 1.429617693539 | 64.8341% | 81.8009% |
| Current class + pitch third | 10 | 1.408978665705 | 65.2133% | 82.1801% |

The exported class/third model beats the overall baseline in log loss.
Second-half results are for reporting only; they never select alpha or
update training counts. This single-match result does not establish
performance on other matches.

Per-outcome class/third results follow. A hit rate is the proportion of
rows with that actual outcome ranked first (recall); `n/a` means no such
outcome occurred among scored pairs.

| Next class | Same count | Same hit rate | Other count | Other hit rate |
| --- | ---: | ---: | ---: | ---: |
| Pass | 383 | 82.77% | 70 | 18.57% |
| Drive | 360 | 93.89% | 45 | 0.00% |
| Header | 0 | n/a | 2 | 0.00% |
| High Pass | 44 | 0.00% | 5 | 0.00% |
| Out | 31 | 6.45% | 10 | 0.00% |
| Cross | 13 | 0.00% | 10 | 0.00% |
| Throw In | 0 | n/a | 21 | 85.71% |
| Shot | 7 | 0.00% | 5 | 0.00% |
| Ball Player Block | 2 | 0.00% | 14 | 0.00% |
| Player Successful Tackle | 2 | 0.00% | 22 | 0.00% |
| Free Kick | 0 | n/a | 8 | 0.00% |
| Goal | 1 | 0.00% | 0 | n/a |

Accuracy is concentrated in common outcomes; many rare outcomes have no
top-1 hits. See the generated report for exact counts, hit counts, full
precision metrics and equivalent baseline/class-only breakdowns.

## Verification

- `tests/test_next.py`: 26 focused tests, including halftime boundaries,
  unseen-state backoff, missing positions, exact chronological tuning/refit,
  second-half training isolation, serialization precision and atomic-write
  failure handling. Uses the shared fixture and validators.
- Full suite: 70 passed, 11 skipped. Skips cover five inapplicable contract
  cases and three tests each for the unimplemented win/shot models.
- Real-match CLI: 2,085 validated entries; all probabilities and all three
  approaches' metrics independently recomputed with CSV/Counter arithmetic.
- Removing the last 100 real second-half events preserves all earlier
  exported predictions exactly.

Video alignment and replay browser behavior were not checked; those are
outside this model package's scope. Shared contracts, data prep and other
owners' model folders were left unchanged.
