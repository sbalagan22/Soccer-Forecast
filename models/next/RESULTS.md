# Real unseen-match evaluation

Completed 2026-11-30 using the committed frozen pipeline and fixed split.
Training: 118575 and 118576 (4,242 within-half pairs). Tuning: 118577
(1,943 pairs). Test: 118578 (2,104 pairs, 412 non-Pass/Drive outcomes).
117092 remains the original one-match demo and was excluded from this fit.

| Approach | Test log loss | Top-1 | Top-3 | Non-Pass/Drive top-1 |
| --- | ---: | ---: | ---: | ---: |
| Overall frequencies | 1.808733 | 34.60% | 76.24% | 0/412 (0.00%) |
| Current class | 1.326968 | 64.69% | 84.08% | 47/412 (11.41%) |
| Current class + third | 1.285112 | 65.11% | 85.60% | 38/412 (9.22%) |

Both conditional models selected alpha 10 using the tuning match only.
The artifact was frozen before the test CSV existed and test scoring ran
once. Its SHA-256 was unchanged by evaluation and inference:
`ef95d99a8b8dab87da5a213ef2203c46fcde3b3fc4b8cca04bee1fa32a6212b5`.
No forecast code, smoothing grid or split changed after seeing the test.

All 12 BAS/GSR sources passed their pinned source hashes. The four CSVs
passed shared validation; position coverage was 99.57%, 99.06%, 98.41%
and 99.72% respectively. An initial in-memory missing-value validator
issue was resolved by validating the serialized CSV, as shared data prep
does. Source labels and model code were unchanged. A Shot 1.8 seconds
before a Goal in 118576 involved different players and was retained as
two distinct original events.

Frozen inference produced 2,106 validated predictions, all out of sample.
Prefixes of 100, 1,127 and 2,006 events matched the full output exactly.
This is evidence on one unseen annotated match; rare outcomes remain weak
and raw-video detection has not been tested.

Local run evidence is under ignored `jobs/real-unseen-run/`: `model.json`,
`freeze_record.json`, `test_report.json`, `preparation_summary.json`,
`inference_verification.json`, and `heldout/predictions/next.json`.
Raw sources, credentials and generated job files are not committed.
See `FROZEN.md` for the reproduction commands and `VIDEO_INPUTS.md` for
the separate footage-to-events requirements.
