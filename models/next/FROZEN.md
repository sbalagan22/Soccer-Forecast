# Frozen Model 2: annotated-match milestone

**Current status:** the real experiment has completed. See [RESULTS.md](RESULTS.md)
for the fixed-split scores and frozen-artifact checks. Access-blocker notes
below record the initial implementation environment; the four CSVs and raw
sources are now available locally, but are not included in this branch.

The original `python -m models.next <job_dir>` demo is unchanged. Its
first-half fit and second-half scores remain a reference for match 117092.
The new `python -m models.next.frozen` commands train on separate matches
and predict from saved counts without learning from the target match.

## Train, tune and test policy

The committed `split_plan.json` fixes these roles before real fitting:

| Role | Match IDs | Use |
| --- | --- | --- |
| Training | 118575, 118576 | Both halves supply transition counts and the prior |
| Tuning | 118577 | Both halves select each conditional model's smoothing |
| Independent test | 118578 | Both halves scored only after the artifact is frozen |
| Demo/reference | 117092 | Existing demo; never fresh evidence of generalization |
| Reserved | 128058 | Not downloaded, fitted, tuned or evaluated |

IDs are keys in the manifest, never inferred from event IDs (which restart
in each match). Paths are relative to the manifest's directory. Each role
must be nonempty and IDs and file paths must be disjoint. The loader rejects
117092 in any experimental role. Copying or renaming a CSV does not create
an independent match: normalized CSV SHA-256 fingerprints also reject
identical development/test content. Fingerprints catch exact copies;
the person preparing data remains responsible for truthful stable IDs and
source provenance, including recognizing altered copies of the same match.

Each match is validated independently with the frozen shared contract.
Pairs join only adjacent events in the same match and half. The last row
of every half is unscored, but receives a prediction during inference.
Missing positions use `unk`, exactly as in the demo.

Training pools the training matches' within-half pairs for all three
approaches: overall frequencies, current class, and current class/third.
The prior and state smoothing formulas are unchanged. Conditional alphas
are chosen independently from `[1, 3, 10, 30, 100]` using pooled tuning-pair
log loss; ties choose the smaller alpha. **Counts remain fitted only on
training matches**, with no subsequent train+tune refit. Test CSVs are not
opened during training, and may be absent until evaluation.

## Exact commands

Run from the repository root with the existing `.venv` activated:

```powershell
.\.venv\Scripts\Activate.ps1

# Existing single-match demo; job must contain the committed events.csv.
python -m models.next jobs/model-next

# New: fit train matches, select alpha on tuning matches, save frozen JSON.
python -m models.next.frozen train models/next/split_plan.json jobs/model-next-frozen/model.json

# New: compare all three approaches on the registered, untouched test match.
python -m models.next.frozen evaluate jobs/model-next-frozen/model.json models/next/split_plan.json jobs/model-next-frozen/test_report.json

# New: predict a target CSV using only the saved model.
New-Item -ItemType Directory -Path jobs/model-next-unseen -Force
Copy-Item data/shared/matches/118578.csv jobs/model-next-unseen/events.csv
python -m models.next.frozen infer jobs/model-next-frozen/model.json 118578 jobs/model-next-unseen

# Tests: Model 2, then the entire shared/repository suite.
python -m pytest tests/test_next.py tests/test_next_frozen.py -q
python -m pytest -q -rs
```

On a fresh checkout, real training fails clearly until the four prepared
CSVs below are supplied. The inference command also accepts any other new stable match
ID and a job folder containing a valid annotated CSV; it does not need a
manifest, training files, tuning files, or any target training labels.

The artifact is versioned JSON, not pickle. It contains source/revision,
data kind (`real` or `synthetic`), development IDs and content fingerprints,
event/pair counts, reserved test IDs, the exact 24 outcomes, pitch-state
definition, per-state training counts, selected alphas and tuning scores.
Loading checks compatible semantics, valid counts/states and provenance,
then reconstructs the prior exclusively from **saved training counts**.
Target rows never calculate priors or smoothing. Loaded inference does not
call fitting. Changing or deleting future target rows leaves earlier
predictions identical, including during the first half.

Inference writes the existing `predictions/next.json` contract atomically,
with full float precision and **every entry `in_sample: false`**. It rejects
development match IDs and identical content under a new ID. Use a separate
job directory from the demo to keep its evaluation report distinct.
Inference and evaluation never modify the artifact; CLI output paths
cannot overwrite their manifest/input CSV/artifact.

Evaluation loads only registered test matches, rejects overlap and changed
split/source metadata, and writes pooled and per-match scores for all
three approaches. Metrics are natural-log loss, joint class/team top-1,
top-3, per-outcome counts/hit rates, and top-1 restricted to actual outcomes
whose class is neither Pass nor Drive. The latter includes its denominator;
an absent category is `null`. Pooled scores weight event pairs rather than
weighting each match equally. Ties use the shared class/outcome order.
The report includes match IDs, match count, pair count, hashes and alphas.

## Data inventory and exact access blocker

Local real data: only `data/shared/events.csv` for 117092 (2,085 events).
There are no additional prepared match CSVs, BAS/GSR originals, or videos.
The shared synthetic fixture is `tests/fixtures/events.csv`.

`import_data/downloads.md` lists SoccerTrack v2 as the same annotation
source. Public metadata verified dataset `atomscott/soccertrack-v2`, revision
`325bd4c57ee8e135ab652f3921d274526ada496b`, with gated access (`auto`).
Anonymous HEAD requests for the first required BAS and GSR files both
returned HTTP 401. No Hugging Face credentials are configured here.
No raw match data or credentials were downloaded or committed.

The direct model inputs still missing are:

```text
data/shared/matches/118575.csv
data/shared/matches/118576.csv
data/shared/matches/118577.csv
data/shared/matches/118578.csv
```

To prepare those CSVs, accept the dataset conditions on the
[SoccerTrack v2 page](https://huggingface.co/datasets/atomscott/soccertrack-v2)
and log in locally with `hf auth login`. Do not put tokens in the manifest,
source files, chat, or Git. Download only these 12 files (about 23 GB in
total according to the repository's download notes):

| Match | BAS event annotations | GSR half 1 | GSR half 2 |
| --- | --- | --- | --- |
| 118575 | `bas/118575/118575_12_class_events.json` | `gsr/118575/118575_1st.json` | `gsr/118575/118575_2nd.json` |
| 118576 | `bas/118576/118576_12_class_events.json` | `gsr/118576/118576_1st.json` | `gsr/118576/118576_2nd.json` |
| 118577 | `bas/118577/118577_12_class_events.json` | `gsr/118577/118577_1st.json` | `gsr/118577/118577_2nd.json` |
| 118578 | `bas/118578/118578_12_class_events.json` | `gsr/118578/118578_1st.json` | `gsr/118578/118578_2nd.json` |

After login/terms acceptance, the exact PowerShell download loop is:

```powershell
foreach ($matchId in @("118575", "118576", "118577", "118578")) {
    hf download atomscott/soccertrack-v2 --repo-type dataset --revision 325bd4c57ee8e135ab652f3921d274526ada496b --include "bas/$matchId/${matchId}_12_class_events.json" "gsr/$matchId/${matchId}_1st.json" "gsr/$matchId/${matchId}_2nd.json" --local-dir data/soccertrack
}
```

`data/soccertrack/` is ignored. Keep artifacts/reports under ignored `jobs/`.
Video, `raw/` and reconstructed `ball/` files are not needed for this
annotated-CSV experiment; `ball/` must not be used.

Preparation needs the checks in `import_data/csv_create_prompt.md`: verify
match IDs, each half's time origin, team identity across the side swap,
frame alignment, actor-position joins, attacking direction and goal/shot
label semantics. The established mapping is BAS upper-case `label.title()`
to the 12 shared classes, with Goal its own event rather than also a Shot.
The shared validator rejects unknown classes. **Mapping and coordinate
checks have not been run on the missing new matches.**

The current shared `data_prep` command is hard-coded to 117092. It cannot
prepare these four IDs through its CLI yet. Have the shared-data owner
prepare the four validated CSVs using those notes, or supply existing CSVs
with verified provenance. This milestone leaves shared data prep unchanged.
Do not fabricate new-match positions or label fixture copies as real data.

## What actually ran

- Real 117092 demo rerun: 2,085 validated predictions, 1,055 second-half
  pairs; class/third log loss 1.408978665705, top-1 65.2133%, top-3 82.1801%.
  Every prediction and the full report match commit `917f604` exactly.
- All new CLI commands ran on explicitly **synthetic** fixture variants:
  two training matches/78 pairs, one tuning match/39 pairs, and two test
  matches/78 pairs. They exercise IDs/splits and persistence, not independent
  soccer matches. The saved artifact and report say `data_kind: synthetic`.
- Frozen synthetic test scores, useful only to reproduce the smoke test:

| Approach | Log loss | Top-1 | Top-3 | Non-Pass/Drive top-1 |
| --- | ---: | ---: | ---: | ---: |
| Overall | 2.691259 | 16.67% | 43.59% | 0.00% |
| Class | 1.536151 | 41.03% | 79.49% | 35.00% |
| Class/third | 1.144579 | 53.85% | 88.46% | 45.00% |

Synthetic smoke outputs are under `jobs/frozen-fixture/`: `model.json`,
`evaluation.json`, and `target/predictions/next.json`. The target has 41
validated predictions; the synthetic artifact selects alpha 1 for both
conditional approaches. These numbers are **not generalization evidence**.
The unit tests reproduce the entire workflow from the committed fixture.

The full suite passed: 107 tests, with 11 expected skips (five inapplicable
validator cases; three each for the unimplemented win/shot models).
Model 2 accounts for 63 passing tests, including 37 frozen-flow tests.

The subsequent real experiment is recorded in [RESULTS.md](RESULTS.md).
Detector behavior remains unverified; see `VIDEO_INPUTS.md` for its first test.
