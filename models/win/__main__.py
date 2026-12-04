"""python -m models.win <job_dir>: reads <job_dir>/events.csv, writes <job_dir>/predictions/win.json."""
import json
import os
import sys
from pathlib import Path

from contracts import validate_events, validate_predictions

from .model import predict


def main(job):
    job = Path(job)
    try:
        events = validate_events(job / "events.csv")
    except (OSError, ValueError) as e:
        sys.exit(f"win: fix {job / 'events.csv'}: {e}")
    preds = []
    for r, (a, d, b) in zip(events.itertuples(), predict(events)):
        a, d = round(a, 6), round(d, 6)
        # b takes the rounding remainder so the three always sum to 1 within the validator's tolerance
        preds.append({"event_id": int(r.event_id), "half": int(r.half), "time_ms": int(r.time_ms),
                      "p_a_win": a, "p_draw": d, "p_b_win": round(1 - a - d, 6)})
    out = {"schema_version": 1, "model": "win", "predictions": preds}
    validate_predictions(out, events, "win")
    path = job / "predictions" / "win.json"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name("win.json.tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, path)
    print(f"win: wrote {len(preds)} predictions to {path} (assumed goal rates, not validated)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m models.win <job_dir>")
    main(sys.argv[1])
