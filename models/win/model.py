"""Win chance: Poisson goals for the time left, given the score so far. Guide: docs/MODEL_1_WIN.md.
Assumed goal rates, not validated: one match cannot show the percentages are accurate."""
from math import exp, factorial

# Estimates and choices, not facts.
LAMBDA = 2.2  # goals per team per match: 44 goal events over 10 dataset matches
HALF_S = 47 * 60  # 45 minutes plus a guess of 2 for added time. Never the real length of a half
MAX_GOALS = 12  # cut-off for the Poisson sum


def pmf(mean):
    p = [exp(-mean) * mean**k / factorial(k) for k in range(MAX_GOALS + 1)]
    total = sum(p)
    return [v / total for v in p]


def time_left(half, time_ms):
    """Fraction of the match left, from the clock so far only."""
    left_in_half = max(0, HALF_S - time_ms / 1000)
    remaining = left_in_half + (HALF_S if half == 1 else 0)
    return remaining / (2 * HALF_S)


def win_probs(goals_a, goals_b, r, lam_a=LAMBDA, lam_b=LAMBDA):
    """(A win, draw, B win) when each team's remaining goals are Poisson with mean lam * r."""
    win = draw = loss = 0.0
    for i, pa in enumerate(pmf(lam_a * r)):
        for j, pb in enumerate(pmf(lam_b * r)):
            diff = goals_a + i - goals_b - j
            if diff > 0:
                win += pa * pb
            elif diff == 0:
                draw += pa * pb
            else:
                loss += pa * pb
    return win, draw, loss


def predict(events):
    """One (A win, draw, B win) per row, meaning "after this event". A Goal row counts for its team first."""
    goals = {"A": 0, "B": 0}
    out = []
    for cls, team, half, time_ms in zip(events["class"], events["team"], events["half"], events["time_ms"]):
        if cls == "Goal":
            goals[team] += 1
        out.append(win_probs(goals["A"], goals["B"], time_left(int(half), int(time_ms))))
    return out
