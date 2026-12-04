# Model 2 implementation plan

Spec: `docs/MODEL_2_NEXT_MOVE.md`, `docs/ARCHITECTURE.md`, and `CLAUDE.md`.
Scope: `models/next/` and `tests/test_next.py`; shared contracts/data and other models stay untouched.

1. Write focused tests, observe failure, then implement state construction,
   within-half pairs, Laplace prior and state smoothing in `model.py`.
   Verify pitch boundaries, absent coordinates, same/other labels, unseen
   states, positive normalized probabilities and no halftime transition.
2. Test then implement first-half-only training and chronological 70/30
   pair split; tune each conditional approach over `[1, 3, 10, 30, 100]`
   by validation log loss (ties choose the smaller alpha). Refit on all
   first-half pairs. Compare overall frequencies, class, and class/third.
   Verify exact split/refit counts and independence from second-half changes.
3. Test then implement evaluation (natural-log loss, top-1/top-3 and
   per-outcome counts/hit rates) and the CLI. Use shared validators for
   input and output; write JSON atomically with full float precision.
   Predict the terminal event of each half too; only labeled pairs score.
   Print the comparison and write `predictions/next.json` plus an evaluation
   report in the ignored job directory. Reject fewer than two training pairs
   with an actionable message; no scored pairs gives unavailable metrics.
4. Run the shared/full suite and real-match CLI; independently recompute
   metrics and validate JSON, inspect the final diff, then commit on
   `feat/model-next`. Create a draft PR only if write access is available.

Review focus: missing positions; both pitch cutoffs; terminal rows; tiny
training sets; empty second-half evaluation; no dependence on future events;
serialization precision and safe replacement of prior output.

Execution record:
- Core tests failed on the missing model module, then 17 passed.
- Pipeline/CLI tests failed on the missing pipeline and original stub,
  then all 26 focused tests passed.
- Full suite: 70 passed, 11 expected skips. Real-match output validated for
  all 2,085 rows; independent probability/metric recomputation and removal
  of the final 100 second-half events passed. Results are in `README.md`.
- Final author review: checked scope, split/refit logic, terminal rows,
  missing values, probability precision, atomic replacement and errors.
- GitHub connector and local CLI both report `push: false`; publishing
  the branch/draft PR is blocked by repository permissions.
