"""Prediction export and held-out evaluation for Model 2."""
import json
from math import log
import os
from pathlib import Path
import tempfile

from contracts import validate_predictions
from contracts.validate import NEXT_KEYS
from .model import TRAIN_FRACTION, build_pairs, predict, state_for


def score(predictions, actual):
    if len(predictions) != len(actual):
        raise ValueError("predictions and actual must have the same length")
    outcomes = {outcome: {"count": 0, "top_1_hits": 0, "top_1_accuracy": None}
                for outcome in NEXT_KEYS}
    loss, top_1, top_3 = 0.0, 0, 0
    for probs, outcome in zip(predictions, actual):
        # Stable ties follow the shared class order, then same before other.
        ranked = sorted(NEXT_KEYS, key=probs.get, reverse=True)
        hit = ranked[0] == outcome
        loss -= log(probs[outcome])
        top_1 += hit
        top_3 += outcome in ranked[:3]
        outcomes[outcome]["count"] += 1
        outcomes[outcome]["top_1_hits"] += hit
    for row in outcomes.values():
        if row["count"]:
            row["top_1_accuracy"] = row["top_1_hits"] / row["count"]
    n = len(actual)
    return {"rows": n, "log_loss": loss / n if n else None,
            "top_1_accuracy": top_1 / n if n else None,
            "top_3_accuracy": top_3 / n if n else None,
            "per_outcome": outcomes}


def make_predictions(events, trained, in_sample=None):
    result = trained["class_third"]
    payload = {
        "schema_version": 1, "model": "next",
        "predictions": [
            {"event_id": int(row["event_id"]), "half": int(row["half"]),
             "time_ms": int(row["time_ms"]),
             "in_sample": int(row["half"]) == 1 if in_sample is None else in_sample,
             "probs": predict(result["model"], state_for(row), result["alpha"])}
            for row in events.to_dict("records")
        ],
    }
    validate_predictions(payload, events, "next")
    return payload


def evaluate(events, trained):
    """Score labeled second-half events only; never select a model here."""
    first = events[events["half"].astype(int) == 1]
    second = events[events["half"].astype(int) == 2]
    n = len(build_pairs(first))
    split = int(TRAIN_FRACTION * n)
    report = {"training_half": 1, "training_pairs": n,
              "tuning_train_pairs": split, "tuning_validation_pairs": n - split,
              "evaluation_half": 2, "approaches": {}}
    for approach, result in trained.items():
        pairs = build_pairs(second, approach)
        metrics = score([predict(result["model"], state, result["alpha"])
                         for state, _ in pairs], [outcome for _, outcome in pairs])
        report["approaches"][approach] = {
            "alpha": result["alpha"], "validation_losses": result["validation_losses"],
            **metrics,
        }
    return report


def write_json(path, payload):
    """Write full float precision to a sibling temp file, then replace atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, allow_nan=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
