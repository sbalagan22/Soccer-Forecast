"""Win chance model tests (docs/MODEL_1_WIN.md)."""
import pandas as pd
import pytest

from models.win.model import HALF_S, predict, time_left, win_probs


@pytest.mark.parametrize("score", [(0, 0), (2, 1), (0, 3)])
@pytest.mark.parametrize("r", [0, 0.3, 1])
def test_probabilities_sum_to_one(score, r):
    assert sum(win_probs(*score, r)) == pytest.approx(1, abs=1e-9)


def test_level_score_is_symmetric():
    a, _, b = win_probs(0, 0, 1)
    assert a == pytest.approx(b)


def test_a_goal_raises_the_scorers_win_chance():
    assert win_probs(1, 0, 0.5)[0] > win_probs(0, 0, 0.5)[0]
    assert win_probs(0, 1, 0.5)[2] > win_probs(0, 0, 0.5)[2]


def test_same_lead_is_safer_with_less_time_left():
    assert win_probs(1, 0, 0.1)[0] > win_probs(1, 0, 0.9)[0]


def test_no_time_left_gives_the_actual_result():
    assert win_probs(2, 1, 0) == (1.0, 0.0, 0.0)
    assert win_probs(1, 1, 0) == (0.0, 1.0, 0.0)
    assert win_probs(0, 4, 0) == (0.0, 0.0, 1.0)


def test_time_left_uses_the_clock_only():
    assert time_left(1, 0) == 1
    assert time_left(2, 0) == 0.5
    assert time_left(1, HALF_S * 1000) == 0.5  # 1st half over, whatever its real length
    assert time_left(2, 10 * HALF_S * 1000) == 0  # never negative


def test_goal_row_counts_before_its_own_prediction():
    ev = pd.DataFrame({"class": ["Pass", "Goal", "Pass"], "team": ["A", "A", "B"],
                       "half": ["1", "1", "1"], "time_ms": ["1000", "2000", "3000"]})
    before, after, later = predict(ev)
    assert after[0] > before[0]
    assert later[0] > before[0]  # B's pass is not a goal, so A keeps the lead
