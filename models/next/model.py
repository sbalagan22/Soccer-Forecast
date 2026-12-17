"""Smoothed next-event counts, trained and tuned on the first half only."""
from collections import Counter, defaultdict
from math import log

import pandas as pd

from contracts.validate import NEXT_KEYS

ALPHAS = (1, 3, 10, 30, 100)
APPROACHES = ("overall", "class", "class_third")
TRAIN_FRACTION = 0.7
THIRD_BOUNDARY = 17.5


def state_for(row, approach="class_third"):
    if approach == "overall":
        return None
    if approach == "class":
        return row["class"]
    x = row["x_m"]
    if x == "" or pd.isna(x):
        third = "unk"
    else:
        x = float(x)
        third = "def" if x < -THIRD_BOUNDARY else "att" if x > THIRD_BOUNDARY else "mid"
    return row["class"], third


def build_pairs(events, approach="class_third"):
    """Only the current row supplies features; terminal rows have no label."""
    rows = events.to_dict("records")
    return [
        (state_for(current, approach), f"{following['class']}|"
         f"{'same' if following['team'] == current['team'] else 'other'}")
        for current, following in zip(rows, rows[1:])
        if current["half"] == following["half"]
    ]


def fit(pairs):
    overall = Counter(outcome for _, outcome in pairs)
    by_state = defaultdict(Counter)
    for state, outcome in pairs:
        by_state[state][outcome] += 1
    prior = {outcome: (overall[outcome] + 1) / (len(pairs) + len(NEXT_KEYS))
             for outcome in NEXT_KEYS}
    return prior, dict(by_state)


def predict(model, state, alpha):
    prior, by_state = model
    counts = by_state.get(state, {})
    n = sum(counts.values())
    if alpha is None or n == 0:
        return prior.copy()
    return {outcome: (counts.get(outcome, 0) + alpha * prior[outcome]) / (n + alpha)
            for outcome in NEXT_KEYS}


def train(events):
    """Tune on chronological 70/30 first-half pairs, then refit on all of them.

    The second half is never passed to fitting or alpha selection. A boundary
    between training and validation pairs is allowed; halftime is not.
    """
    first = events[events["half"].astype(int) == 1]
    if len(first) < 3:
        raise ValueError("events.csv needs at least 3 first-half events for 70/30 tuning")
    trained = {}
    for approach in APPROACHES:
        pairs = build_pairs(first, approach)
        split = int(TRAIN_FRACTION * len(pairs))
        losses = {}
        alpha = None
        if approach != "overall":
            early_model = fit(pairs[:split])
            validation = pairs[split:]
            losses = {
                candidate: -sum(log(predict(early_model, s, candidate)[o])
                                for s, o in validation) / len(validation)
                for candidate in ALPHAS
            }
            alpha = min(losses, key=losses.get)
        trained[approach] = {"model": fit(pairs), "alpha": alpha,
                             "validation_losses": losses}
    return trained
