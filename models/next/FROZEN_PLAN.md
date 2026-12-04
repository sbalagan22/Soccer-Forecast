# Frozen Model 2 milestone

Continue `feat/model-next` after `917f604`; preserve the single-match command.
No new dependencies or shared schema/data-prep changes.

## Fixed real-data split (before fitting)

Source: SoccerTrack v2, `atomscott/soccertrack-v2`, revision
`325bd4c57ee8e135ab652f3921d274526ada496b`.
Train: 118575, 118576. Tune: 118577. Test: 118578.
117092 is a demo/reference only; 128058 is reserved and unused.
All halves of a match stay in one role. The split manifest supplies stable
match IDs without adding columns to the frozen shared event contract.

## Implementation and verification steps

1. Add tests first for disjoint match IDs, canonical CSV fingerprints,
   duplicate-file aliases, per-match/half pairing, lazy loading (training
   never reads test files), and missing files. Implement `matches.py`.
2. Test then implement frozen training and safe versioned JSON artifacts in
   `frozen.py` / `artifact.py`: pool within-half pairs from training matches;
   select each conditional alpha using only tuning matches, using the
   existing grid/model. Keep fitted counts from training matches only.
   Store split IDs, data kind, fingerprints/counts and tuning diagnostics.
   JSON avoids executing deserialized code. Validate loaded states/counts,
   outcome order, feature definition, alphas and provenance.
3. Test round trips, unseen-match inference and truncation in both halves.
   Reuse shared validation and atomic output; frozen inference never calls
   fit/train or calculates a prior from target data. Mark every target
   prediction `in_sample: false`; reject seen development IDs or aliases.
4. Test then implement held-out evaluation and three CLI subcommands:
   train, evaluate, infer. Test metrics are pooled by event pair and also
   shown per match, for all three approaches, including non-Pass/Drive
   top-1. Reject changed development plans or test/development overlap.
5. Run focused/shared/full suites, preserve exact 117092 predictions and
   metrics, smoke-test all new commands on labeled synthetic fixtures.
   Record real data access blockers and raw-video detector requirements.
   Commit tested code then documentation separately from the demo commit.

## Review focus

- No pair crosses a half or match; last rows still receive predictions.
- No target labels, future rows, priors or alpha enter inference.
- Test files need not exist at training time and never select alpha.
- Stable IDs plus canonical content hashes catch renamed development data.
- Artifacts reject invalid counts/states/versions and preserve float results.
- Synthetic metrics never imply generalization; missing real data stays open.

## Initial verification

Clean checkout; local and remote main both e2bfeb4; demo commit exists and
is not merged/published. Real demo again produced 2,085 predictions and
1,055 scored pairs: log loss 1.408978665705, top-1 65.2133%, top-3 82.1801%.
Only `data/shared/events.csv` is available locally. Dataset metadata is
public (`gated: auto`), but required BAS/GSR HEAD requests returned 401.
No raw files or credentials downloaded. GitHub currently reports no push
permission. Repository inspection found annotation conversion, but no
video-to-event detector, video assets, or replay implementation.

## Execution record

- Match-loading tests failed on the absent module, then 9 passed.
- Core artifact/training/inference tests failed on absent modules, then
  passed with exact save/load prediction equality and no-refit guards.
- CLI tests failed on the missing command entry point, then passed.
- Final suite: 107 passed, 11 expected skips; 63 Model 2 tests include 37
  frozen-flow tests. Added unequal-match-size weighting and blank-position
  checks in addition to the isolation and truncation cases.
- All three new commands ran on synthetic fixture variants, with a saved
  synthetic artifact; real-data training exits nonzero and lists missing
  match CSVs without creating a misleading real artifact.
- Compared all real 117092 predictions and the entire report with the
  known demo commit: exact equality. No shared or other-owner files changed.
- Checked configured Hugging Face access without exposing credentials:
  none is configured. Real data and raw-video checks stay explicitly open.
- Final author review covered split leakage, saved counts, loaded feature
  compatibility, same/other labels, atomic outputs and evidence labeling.
- GitHub connector and local CLI both confirm `push: false`; no draft PR
  can be published from this account without repository write access.
