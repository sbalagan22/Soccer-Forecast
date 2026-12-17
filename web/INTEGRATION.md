# Integrated one-match demo verification

Verified 2026-12-04 in the isolated `feat/demo-integration` checkout.
The candidate combines the existing team stack through `feat/model-win`
(`956885d`, PRs #1–#5) with Kevin's Model 2 (PR #6), plus the Next Move
replay integration. Team `main` and other feature branches were not changed.

## Added behavior

- Load `next.json` and the current event/team from `events.csv`.
- Show the top three joint next-class/team predictions in the page and
  wide-video HUD; translate same/other using the matching event's team.
- Share the existing per-half clock with shot, win and player tracks.
- Reject mismatched event IDs/timestamps rather than show a stale forecast.
- Label training-half predictions and keep win/shot available if Next Move
  is missing. Selecting the already-active half preserves the clock.
- Optionally stream authorized original videos through server-only Vite
  proxy URLs; local `web/public/half1.mp4` and `half2.mp4` remain supported.

## Evidence

- Python combined suite: **173 passed, 5 inapplicable contract skips**.
- Web: **14 tests passed**, TypeScript clean, production build passed.
- All three models generated **2,085 predictions** from real match 117092;
  IDs, halves and timestamps match all 2,085 source rows in each output.
- Both actual 3840×1906 panorama halves played and sought successfully.
  The player overlay used compact tracks generated from the original,
  hash-verified GSR files: 67,375 frames/23 tracks in half 1 and 67,549
  frames/33 tracks in half 2. No model reads these display tracks.
- First-half browser samples: video seconds 1, 10, 1696.23/1696.26,
  2369.79/2369.82, 2690.99/2691.02, and 2694. The paired samples bracket
  each goal and selected the correct events before and after the boundary.
- Second-half samples: 1, 1.5, 11, 2319.03/2319.06, and 2702 seconds.
  After subtracting the original stream's 1.0 s start, 2319.03 selected
  event 1965 and 2319.06 selected goal event 1966 (event time 2318.040 s).
  The displayed score changed to **A 3–1 B** during real playback.
- At each sample, all three model displays matched the source event and
  JSON values; all top-three labels and percentages matched Next Move.
- No asset warnings or browser console errors. At 390 px width there was
  no horizontal overflow and the accessible top-three list remained present.
- Screenshots and generated assets remain under ignored local job/public
  paths. Signed media URLs and credentials are not in source or the bundle.

This was a sampled real-video walkthrough, including actual playback in
both halves; it was not uninterrupted viewing of all 90 minutes. Team
review/merge remains necessary. Position tags retain the source tracking's
approximate pitch-grid accuracy. Experimental `shot_live` code is present
in the upstream stack but is not displayed or newly validated here.

The demo uses annotated events/tracking, not a raw-video event detector.
Model 2's separate real unseen-match results are in
`models/next/RESULTS.md`; this walkthrough did not retune that artifact.
See `web/README.md` for setup. Temporary authorized stream URLs expire;
renew them or use local originals for a later replay session.
