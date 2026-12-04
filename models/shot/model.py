"""Shot chance: will the acting team have a Shot or Goal in the next WINDOW events? Guide: docs/MODEL_3_SCORING.md."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from contracts import CLASSES

WINDOW = 10  # events ahead, both teams count. A choice, not a fact
ATTEMPTS = ("Shot", "Goal")  # a goal is its own row, never also a Shot (checked on 117092 only)
# Rough heuristic, not fitted or validated: goals / (shots + goals) over ten matches, ignoring shot position.
GOAL_PER_SHOT = 44 / 310
C_GRID = (0.01, 0.1, 1)  # regularisation strengths tried
C_DEFAULT = 0.1  # kept when the tuning slice cannot choose
VAL_SHARE = 0.3  # last share of the 1st half used to choose C
USE_REGRESSION = True  # False ships the base rate (the guide's rule if the model does not beat it)


def first_half(events):
    return (events["half"].astype(int) == 1).to_numpy()


def labels(events):
    """events: rows sorted by half, then time. 1 if the same team has an attempt in the next WINDOW rows
    of the same half. The acting team is not always the team with the ball (blocks, tackles)."""
    half, cls, team = (events[c].tolist() for c in ("half", "class", "team"))
    n = len(half)
    return np.array([int(any(cls[j] in ATTEMPTS and team[j] == team[i] and half[j] == half[i]
                             for j in range(i + 1, min(i + 1 + WINDOW, n))))
                     for i in range(n)], dtype=int)


def geometry(x, y):
    """Distance (m) to the goal centre at (52.5, 0) and the angle (rad) its 7.32 m mouth covers."""
    dx = 52.5 - x
    dist = np.hypot(dx, y)
    angle = np.arctan2(7.32 * dx, dx**2 + y**2 - 3.66**2)
    return dist, np.where(angle < 0, angle + np.pi, angle)


def features(events):
    """dist, angle, no_pos and one flag per event class. Unknown dist and angle stay NaN here;
    the model pipeline fills them with the median of the rows it is fitted on."""
    x, y = (pd.to_numeric(events[c].replace("", np.nan)).to_numpy(float) for c in ("x_m", "y_m"))
    dist, angle = geometry(x, y)
    X = pd.DataFrame({"dist": dist, "angle": angle, "no_pos": np.isnan(x).astype(float)})
    for c in CLASSES:
        X[c] = (events["class"] == c).to_numpy(float)
    return X


def base_rate(events):
    """Share of 1st-half rows with a positive label."""
    return float(labels(events[first_half(events)]).mean())


def fit(X, y, c):
    """The imputer and scaler are inside the pipeline, so they only see the rows passed here.
    None when y has one class: nothing to learn, use the base rate."""
    if len(set(y)) < 2:
        return None
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=c, max_iter=1000)).fit(X, y)


def tuning_split(n):
    """Fit on rows [0, train_end), score on rows [val_start, n). Rows whose WINDOW-row label
    would reach into the scored rows are left out of training."""
    val_start = int(n * (1 - VAL_SHARE))
    return max(0, val_start - WINDOW), val_start


def choose_c(X, y):
    """X, y: 1st-half rows in order. Returns (C, {C: validation Brier}, note); C_DEFAULT and {} if it cannot choose."""
    train_end, val_start = tuning_split(len(y))
    y_val = y[val_start:]
    if not y_val.any():
        return C_DEFAULT, {}, f"C={C_DEFAULT} kept: no positives in the last {VAL_SHARE:.0%} of the 1st half"
    scores = {}
    for c in C_GRID:
        m = fit(X.iloc[:train_end], y[:train_end], c)
        if m is None:
            return C_DEFAULT, {}, f"C={C_DEFAULT} kept: one label class in the tuning training rows"
        scores[c] = brier_score_loss(y_val, m.predict_proba(X.iloc[val_start:])[:, 1])
    best, rate = min(scores, key=scores.get), y[:train_end].mean()
    tried = ", ".join(f"C={k} {v:.4f}" for k, v in scores.items())
    return best, scores, (f"C={best}. Tuning on the 1st half: fit rows 1-{train_end}, scored rows "
                          f"{val_start + 1}-{len(y)} ({len(y_val)} rows, {y_val.sum()} positive). Brier {tried}; "
                          f"constant {rate:.3f} scores {brier_score_loss(y_val, np.full(len(y_val), rate)):.4f}")


def regression(events):
    """Logistic regression fitted on the 1st half. Returns (p_shot for every row, note), p_shot None if it cannot fit."""
    first = first_half(events)
    X, y = features(events), labels(events[first])
    c, _, note = choose_c(X[first], y)
    m = fit(X[first], y, c)
    if m is None:
        return None, "1st half has one label class"
    return m.predict_proba(X)[:, 1], f"logistic regression, {note}"


def predict(events):
    """p_shot for every row, using the 1st half only. Returns (p_shot, note)."""
    why = ""
    if USE_REGRESSION:
        p, note = regression(events)
        if p is not None:
            return p, note
        why = f" ({note})"
    rate = base_rate(events)
    return np.full(len(events), rate), f"base rate {rate:.3f}{why}"
