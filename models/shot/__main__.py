"""python -m models.shot <job_dir>: reads <job_dir>/events.csv, writes <job_dir>/predictions/shot.json."""
import json
import os
import sys
from pathlib import Path

from contracts import validate_events, validate_predictions

from .model import GOAL_PER_SHOT, first_half, predict


def main(job):
    job = Path(job)
    try:
        events = validate_events(job / "events.csv")
    except (OSError, ValueError) as e:
        sys.exit(f"shot: fix {job / 'events.csv'}: {e}")
    in_sample = first_half(events)
    if not in_sample.any():
        sys.exit("shot: events.csv has no 1st-half rows to fit on")
    p_shot, note = predict(events)
    preds = [{"event_id": int(r.event_id), "half": int(r.half), "time_ms": int(r.time_ms),
              "in_sample": bool(s), "team": r.team,
              "p_shot": round(float(p), 6), "p_goal_estimate": round(float(p) * GOAL_PER_SHOT, 6)}
             for r, s, p in zip(events.itertuples(), in_sample, p_shot)]
    out = {"schema_version": 1, "model": "shot", "predictions": preds}
    validate_predictions(out, events, "shot")
    path = job / "predictions" / "shot.json"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name("shot.json.tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, path)
    print(f"shot: wrote {len(preds)} predictions to {path} ({note})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m models.shot <job_dir>")
    main(sys.argv[1])
