"""python -m models.shot.report <job_dir>: score the 2nd half of <job_dir>/events.csv, model vs baseline.

Fit on the 1st half, score on the 2nd. Run it once, after the model is final."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from contracts import validate_events

from .model import ATTEMPTS, GOAL_PER_SHOT, USE_REGRESSION, WINDOW, base_rate, features, first_half, labels, regression

DIST_BINS = (0, 20, 35, 50, 70, 120)  # metres to the goal centre, for the table only


def episodes(events):
    """Attempts with no attempt by the same team in the WINDOW rows before it, same half."""
    half, cls, team = (events[c].tolist() for c in ("half", "class", "team"))
    last, count = {}, 0
    for i in range(len(cls)):
        if cls[i] in ATTEMPTS:
            key = (half[i], team[i])
            count += key not in last or i - last[key] > WINDOW
            last[key] = i
    return count


def distance_bins(dist):
    names = [f"{a}-{b} m" for a, b in zip(DIST_BINS, DIST_BINS[1:])]
    bins = pd.cut(pd.Series(dist), DIST_BINS, labels=names, include_lowest=True)
    return bins.cat.add_categories("unknown").fillna("unknown")


def score(events):
    """2nd-half numbers. The model and the baseline are both fitted on the 1st half only."""
    first = first_half(events)
    second = ~first
    p_reg, note = regression(events)
    rate = base_rate(events)
    fitted = p_reg is not None
    p_model = (p_reg if fitted else np.full(len(events), rate))[second]
    p_base = np.full(second.sum(), rate)
    y = labels(events)[second]
    return {"note": note, "rate": rate, "fitted": fitted, "n_first": int(first.sum()), "y": y,
            "p_model": p_model, "p_base": p_base,
            "brier_model": brier_score_loss(y, p_model), "brier_base": brier_score_loss(y, p_base),
            "episodes": episodes(events[second]), "goals": int((events["class"][second] == "Goal").sum()),
            "dist": features(events)["dist"].to_numpy()[second]}


def main(job):
    events = validate_events(Path(job) / "events.csv")
    if set(events["half"]) != {"1", "2"}:
        sys.exit("report: events.csv needs rows in both halves")
    s = score(events)
    y = s["y"]
    print(f"Shot model, 2nd half only. Fitted on {s['n_first']} 1st-half rows, scored on {len(y)} 2nd-half rows.")
    print(f"Model: {s['note']}" + ("" if s["fitted"] else ". Regression could not fit, so Model repeats the baseline."))
    print(f"Baseline: 1st-half positive rate {s['rate']:.4f} for every row")
    print(f"Shipped in shot.json: {'regression' if USE_REGRESSION and s['fitted'] else 'baseline'}\n")
    skill = f"{1 - s['brier_model'] / s['brier_base']:+.3f}" if s["brier_base"] else "n/a"
    print(pd.DataFrame({"Model": [f"{s['brier_model']:.4f}", skill], "Baseline": [f"{s['brier_base']:.4f}", "0"]},
                       index=["Brier score (lower is better)", "Brier skill vs baseline"]).to_string())
    print(f"Rows / positive rows: {len(y)} / {y.sum()}")
    print(f"Separate shot episodes: {s['episodes']}. Positive rows come in clumps, so this is closer to the real "
          "sample size.\nA small Brier difference is likely noise, and one match cannot show the model works "
          "on other matches.\n")

    table = pd.DataFrame({"actual": y, "model": s["p_model"], "baseline": s["p_base"]})
    print("2nd half by distance to goal: mean chance. Should generally fall as distance grows.")
    print(table.groupby(distance_bins(s["dist"]).to_numpy(), observed=True)
          .agg(rows=("actual", "size"), actual=("actual", "mean"), model=("model", "mean"),
               baseline=("baseline", "mean")).round(3).to_string())

    print(f"\np_goal_estimate = p_shot x {GOAL_PER_SHOT:.3f} is a rough heuristic and is not scored "
          f"({s['goals']} goal(s) in the 2nd half).")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m models.shot.report <job_dir>")
    main(sys.argv[1])
