# From raw footage to Model 2 predictions

## What exists

Repository inspection found `data_prep` reading BAS ground-truth event
annotations and GSR position records. It does not recognize events from
video frames. The documented FFmpeg command resizes video; it is not an
event detector. There is no usable video-to-event component, local video
clip, or replay frontend implementation in this checkout.

Consequently no raw-video end-to-end smoke test ran. Ground-truth CSV
replay and the frozen-model fixture smoke test must not be reported as
video detection. Building a detector is outside this Model 2 milestone.

## Exact detector output required

Provide one `events.csv` per match with the existing ordered columns:

```text
event_id,half,time_ms,frame,class,team,actor_id,x_m,y_m
```

| Field | Requirement |
| --- | --- |
| `event_id` | Consecutive integers starting at 1, sorted by half then event time |
| `half` | 1 or 2, with explicit half identification |
| `time_ms` | Nonnegative integer measured from the start of that half's video |
| `frame` | Nonnegative zero-based frame within that half; shared data uses 25 fps |
| `class` | One exact shared class from the list below; Goal is a separate event |
| `team` | A or B, same real team in both halves; A is first-half left-side team |
| `actor_id` | Optional player identity; empty is supported |
| `x_m`, `y_m` | Pitch metres, origin at center; both coordinates oriented so acting team attacks +x; clipped to x ±52.5 and y ±34; both empty if unavailable |

The 12 supported classes are Pass, Drive, Header, High Pass, Out, Cross,
Throw In, Shot, Ball Player Block, Player Successful Tackle, Free Kick,
and Goal. Model 2 uses current `class` and `x_m` for its state, and current
team to interpret whether a predicted outcome belongs to that team or its
opponent. Missing positions map to `unk`; missing classes or teams cannot
silently be guessed into a valid row. Log detector abstentions separately.

Assign a stable match ID outside the CSV (the frozen inference argument).
Do not add a column to the shared contract. Keep detector confidence,
model/version, source-video hash, FPS conversion and calibration metadata
in a sidecar, along with when each event became available to the system.
If a detector uses subsequent frames to recognize an event, record that
lookahead/latency. A prediction at event time must not be called live if
the detector only produced that event later. Freeze the detector and the
next-move artifact before inspecting the evaluation clip's results.

## First end-to-end smoke test once a detector and clip exist

1. Use an authorized short clip (roughly 1–2 minutes) with an explicit
   half/time origin and separately checked reference annotations. Include
   both teams and an event with a missing actor/position. Add a second-half
   or side-swap case before making full-match claims.
2. Run the actual detector on the footage. Save its CSV and provenance
   sidecar, validate with `contracts.validate_events`, and check time/frame
   alignment, stable teams, pitch direction and paired missing coordinates.
3. Measure **detection separately** against human/reference annotations:
   class/team correctness, missed events and false events, per-class
   precision/recall, timing error, position coverage/error, and availability
   latency. For the first smoke test, predeclare a ±1 second event-matching
   tolerance and use one-to-one class/team matches. This is a test choice,
   not an established detector-accuracy standard.
4. Run frozen inference on the detector CSV with a match ID outside the
   development set. Confirm one valid prediction per emitted event, all
   `in_sample: false`, no artifact changes, and identical earlier predictions
   when later video/events are cut off. Also test the detector on prefixes;
   CSV truncation alone does not prove the detector is causal.
5. Measure **next-move prediction separately**: first score on reference
   events to isolate forecast behavior, then score forecasts from detected
   events against the independently matched reference next event. Account
   explicitly for missed/false detections and unmatched forecasts. Report
   log loss, joint class/team top-1/top-3 and non-Pass/Drive top-1 with counts.
   Do not score detector-emitted labels as their own ground truth.

Once `jobs/detected-clip/events.csv` exists, the inference step is:

```powershell
python -m models.next.frozen infer jobs/model-next-frozen/model.json clip-match-id jobs/detected-clip
```

For a 60-second clip extracted from mid-match, preserve the shared time
origin or explicitly document the offset. Positions and detector event
labels must be available by the declared prediction time; reference labels
and future tracking cannot be substituted as inference features.
