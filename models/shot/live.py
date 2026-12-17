"""Experimental: shot chance updated from the ball carrier's tracked position between events. Optional.

    python -m models.shot.live <job_dir> <gsr_1st.json> <gsr_2nd.json>

Reads <job_dir>/events.csv and the two tracking files, writes <job_dir>/predictions/shot_live.json.
shot.json and the model that makes it are unchanged. Not validated: the 2nd-half Brier score in the
report covers event-time predictions only.

Possession assumption: after a Drive (a logged carry) the same player still has the ball. The ball is
not tracked, so this is assumed, not seen. Updates stop, for good, at the first of:
- the next event in the half (from then on the event-time prediction applies),
- MAX_CARRY_S after the Drive,
- a frame where the actor is tracked in fewer than MIN_SEEN of the last TRAIL_FRAMES frames.
Nothing is updated after any other event class: who has the ball after a pass or a tackle is only
known from later events.

Each estimate re-scores the Drive with the shot model as if it were logged at that frame, at the
actor's past-only mean position. The value is the model's output, rising or falling.
"""
import json
import os
import sys
from pathlib import Path

import ijson
import numpy as np
import pandas as pd

from contracts import validate_events
from contracts.validate import X_MAX, Y_MAX

from .model import USE_REGRESSION, choose_c, features, first_half, fit, labels

FPS = 25
MAX_CARRY_S = 6  # a choice: on match 117092, 95% of 1st-half Drives have the next event within 5.9 s
TRAIL_FRAMES = 11  # mean of this frame and the 10 before it, never later frames
MIN_SEEN = 6  # of TRAIL_FRAMES, the actor must be tracked in at least this many
STEP_FRAMES = 5  # one estimate every 0.2 s
LEFT_TEAM = {1: "A", 2: "B"}  # the team on the left attacks +x as is; the other is flipped (docs/ARCHITECTURE.md)
LABEL = "Experimental position-updated estimate"
NOTE = ("Not validated. The shot model's Brier score covers event-time predictions only. These re-score "
        "the latest Drive at the actor's later tracked position, assuming the actor still has the ball.")


def fitted(events):
    """The fit model.regression makes for shot.json: 1st half only, C chosen on the 1st half. None if it cannot fit."""
    first = first_half(events)
    X, y = features(events), labels(events[first])
    c, _, _ = choose_c(X[first], y)
    return fit(X[first], y, c)


def carries(events):
    """[(row, frames)] for each Drive with an actor. frames: every STEP_FRAMES after the Drive, up to
    MAX_CARRY_S, while no later event in the half has happened yet."""
    half, t, frame = (events[c].astype(int).to_numpy() for c in ("half", "time_ms", "frame"))
    cls, actor = events["class"].to_numpy(), events["actor_id"].to_numpy()
    out = []
    for i in range(len(events)):
        if cls[i] != "Drive" or actor[i] == "":
            continue
        nxt = t[i + 1] if i + 1 < len(events) and half[i + 1] == half[i] else None
        frames = [f for f in range(frame[i] + STEP_FRAMES, frame[i] + MAX_CARRY_S * FPS + 1, STEP_FRAMES)
                  if nxt is None or clock(t[i], frame[i], f) < nxt]
        out.append((i, frames))
    return out


def clock(t, frame, f):
    """time_ms of frame f, counted from an event at (t, frame)."""
    return int(t) + (f - int(frame)) * 1000 // FPS


def read_tracks(path, wanted):
    """Raw tracked positions {(frame, actor_id): (x, y)} for the wanted (0-based frame, actor_id) pairs.
    Streams one GSR half file, whose frames are 1-indexed."""
    pos = {}
    with open(path, "rb") as f:
        for a in ijson.items(f, "annotations.item", use_float=True):
            if a.get("supercategory") != "object":
                continue
            key = (int(a["image_id"][-6:]) - 1, str(a["attributes"]["player_id"]))
            if key in wanted:
                p = a["bbox_pitch"]
                pos[key] = (p["x_bottom_middle"], p["y_bottom_middle"])
    return pos


def sign(half, team):
    """1 if the team attacks +x in that half's tracking, else -1 (positions are mirrored in both axes)."""
    return 1 if team == LEFT_TEAM[half] else -1


def trailing(pos, actor, frame):
    """Mean position over this frame and the TRAIL_FRAMES - 1 before it. None if the actor is
    tracked in fewer than MIN_SEEN of them."""
    seen = [pos[(g, actor)] for g in range(frame - TRAIL_FRAMES + 1, frame + 1) if (g, actor) in pos]
    return np.mean(seen, axis=0) if len(seen) >= MIN_SEEN else None


def wanted(events):
    """{half: (frame, actor_id) pairs} that estimates() may read: every frame's window up to the last estimate."""
    out = {1: set(), 2: set()}
    for i, frames in carries(events):
        r = events.iloc[i]
        out[int(r["half"])].update((g, r["actor_id"]) for f in frames
                                   for g in range(f - STEP_FRAMES - TRAIL_FRAMES + 2, f + 1))
    return out


def estimates(events, tracks, m):
    """tracks: {half: read_tracks result}. m: the fitted pipeline. One entry per estimated frame."""
    rows, out = [], []
    for i, frames in carries(events):
        r = events.iloc[i]
        half = int(r["half"])
        k = sign(half, r["team"])
        for f in frames:
            # every frame since the last estimate must pass the tracking check, not only this one
            if any(trailing(tracks[half], r["actor_id"], g) is None for g in range(f - STEP_FRAMES + 1, f)):
                break
            p = trailing(tracks[half], r["actor_id"], f)
            if p is None:
                break
            x = round(min(X_MAX, max(-X_MAX, k * p[0])) + 0.0, 2)
            y = round(min(Y_MAX, max(-Y_MAX, k * p[1])) + 0.0, 2)
            rows.append({"class": "Drive", "x_m": x, "y_m": y})
            out.append({"event_id": int(r["event_id"]), "half": half, "time_ms": clock(r["time_ms"], r["frame"], f),
                        "frame": f, "in_sample": half == 1, "team": r["team"], "actor_id": r["actor_id"],
                        "x_m": x, "y_m": y})
    if rows:
        for e, p in zip(out, m.predict_proba(features(pd.DataFrame(rows)))[:, 1]):
            e["p_shot"] = round(float(p), 6)
    return out


def main(job, gsr_paths):
    job = Path(job)
    try:
        events = validate_events(job / "events.csv")
    except (OSError, ValueError) as e:
        sys.exit(f"shot live: fix {job / 'events.csv'}: {e}")
    m = fitted(events) if USE_REGRESSION and first_half(events).any() else None
    if m is None:
        sys.exit("shot live: needs the fitted regression, but shot.json uses the base rate for these events")
    want = wanted(events)
    tracks = {h: read_tracks(p, want[h]) for h, p in zip((1, 2), gsr_paths)}
    est = estimates(events, tracks, m)
    out = {"schema_version": 1, "model": "shot_live", "label": LABEL, "note": NOTE,
           "settings": {"max_carry_s": MAX_CARRY_S, "trail_frames": TRAIL_FRAMES, "min_seen": MIN_SEEN,
                        "step_frames": STEP_FRAMES},
           "estimates": est}
    path = job / "predictions" / "shot_live.json"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name("shot_live.json.tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, path)
    print(f"shot live: wrote {len(est)} estimates after {len({e['event_id'] for e in est})} Drives to {path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python -m models.shot.live <job_dir> <gsr_1st.json> <gsr_2nd.json>")
    main(sys.argv[1], sys.argv[2:])
