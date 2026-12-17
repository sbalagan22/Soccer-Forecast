"""Shot model tests (docs/MODEL_3_SCORING.md). Shared contract and no-future tests are in test_models_shared.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from contracts import CLASSES, validate_events
from models.shot import model
from models.shot.__main__ import main
from models.shot.model import (GOAL_PER_SHOT, WINDOW, base_rate, features, geometry, labels, predict,
                               regression, tuning_split)

FIXTURE = Path(__file__).parent / "fixtures" / "events.csv"


def run(events, job):
    job.mkdir(parents=True, exist_ok=True)
    events.to_csv(job / "events.csv", index=False)
    main(job)
    return json.loads((job / "predictions" / "shot.json").read_text())["predictions"]


@pytest.fixture
def fixture_events():
    return validate_events(FIXTURE)


def rows(*specs, half=1):
    return pd.DataFrame([{"half": half, "class": c, "team": t} for c, t in specs])


def test_labels_by_hand_15_rows():
    # A Shot by B at row 2; a Goal by A at row 14. WINDOW = 10 rows ahead, both teams count as rows.
    half = rows(("Pass", "B"), ("Pass", "A"), ("Shot", "B"), ("Pass", "A"),
                *[("Pass", "A")] * 10, ("Goal", "A"))
    assert WINDOW == 10 and len(half) == 15
    assert list(labels(half)) == [
        1,  # B: B's shot is 2 rows ahead
        0,  # A: the shot ahead is B's
        0,  # the shot itself: no later B attempt
        0,  # A: the goal is 11 rows ahead, outside the window
        1,  # A: the goal is exactly 10 rows ahead
        1, 1, 1, 1, 1, 1, 1, 1, 1,
        0,  # the goal itself: nothing after it
    ]


def test_labels_never_look_past_half_time():
    events = pd.concat([rows(("Pass", "A"), ("Pass", "A")), rows(("Goal", "A"), half=2)], ignore_index=True)
    assert list(labels(events)) == [0, 0, 0]


def test_base_rate_is_first_half_share_of_positive_rows(fixture_events):
    # Fixture 1st half, by hand: rows 4, 6, 7, 17 and 20 are negative, the other 15 positive.
    assert base_rate(fixture_events) == 15 / 20


def test_output_fields(fixture_events, tmp_path):
    out = run(fixture_events, tmp_path)
    assert [e["in_sample"] for e in out] == list(fixture_events["half"] == "1")
    assert [e["team"] for e in out] == list(fixture_events["team"])
    for e in out:
        assert e["p_goal_estimate"] == pytest.approx(e["p_shot"] * GOAL_PER_SHOT, abs=1e-6)


def test_missing_events_file_exits_with_message(tmp_path):
    with pytest.raises(SystemExit, match="events.csv"):
        main(tmp_path)


def test_no_first_half_rows_exits_with_message(fixture_events, tmp_path):
    second = fixture_events[fixture_events["half"] == "2"].copy()
    second["event_id"] = [str(i) for i in range(1, len(second) + 1)]
    with pytest.raises(SystemExit, match="1st-half"):
        run(second, tmp_path)


def test_geometry_near_goal_beats_halfway_line():
    dist, angle = geometry(np.array([45.0, 0.0]), np.array([0.0, 0.0]))
    assert dist[0] < dist[1] and angle[0] > angle[1]


def test_features_flag_missing_positions_and_one_class_per_row(fixture_events):
    X = features(fixture_events)
    assert list(X.columns) == ["dist", "angle", "no_pos", *CLASSES]
    missing = (fixture_events["x_m"] == "").to_numpy()
    assert missing.sum() == 2 and (X["no_pos"].to_numpy() == missing).all()
    assert X.loc[missing, ["dist", "angle"]].isna().all().all()
    assert X.loc[~missing, ["dist", "angle"]].notna().all().all()
    assert (X[CLASSES].sum(axis=1) == 1).all()


def test_tuning_split_drops_training_rows_whose_labels_reach_validation():
    assert tuning_split(1029) == (710, 720)
    for n in range(200):
        train_end, val_start = tuning_split(n)
        assert 0 <= train_end <= val_start <= n
        if train_end:  # the last training row's label window ends before validation starts
            assert (train_end - 1) + WINDOW < val_start


def test_tuning_fits_only_the_purged_training_rows(fixture_events, monkeypatch):
    first = fixture_events[fixture_events["half"] == "1"]
    X, y = features(first), labels(first)
    seen, real_fit = [], model.fit
    monkeypatch.setattr(model, "fit", lambda X_, y_, c: seen.append(list(X_.index)) or real_fit(X_, y_, c))
    c, scores, _ = model.choose_c(X, y)
    train_end, _ = tuning_split(len(y))
    assert len(scores) == len(model.C_GRID) and c in model.C_GRID
    assert seen == [list(range(train_end))] * len(model.C_GRID)


def test_choose_c_picks_the_lowest_validation_brier(fixture_events):
    first = fixture_events[fixture_events["half"] == "1"]
    X, y = features(first), labels(first)
    train_end, val_start = tuning_split(len(y))
    expected = {}
    for c in model.C_GRID:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        p = pipe.fit(X.iloc[:train_end], y[:train_end]).predict_proba(X.iloc[val_start:])[:, 1]
        expected[c] = np.mean((p - y[val_start:]) ** 2)
    c, scores, note = model.choose_c(X, y)
    assert scores == pytest.approx(expected) and c == min(expected, key=expected.get)
    assert f"scored rows {val_start + 1}-{len(y)}" in note and "constant" in note


def test_choose_c_keeps_the_default_when_validation_has_no_positives(fixture_events):
    first = fixture_events[fixture_events["half"] == "1"].copy()
    first.loc[first["class"] == "Goal", "class"] = "Pass"  # both 1st-half goals sit in the validation rows
    X, y = features(first), labels(first)
    _, val_start = tuning_split(len(y))
    assert y[:val_start].any() and not y[val_start:].any()
    c, scores, _ = model.choose_c(X, y)
    assert (c, scores) == (model.C_DEFAULT, {})


def test_final_model_is_refit_on_the_whole_first_half_with_the_chosen_c(fixture_events):
    first = (fixture_events["half"] == "1").to_numpy()
    X, y = features(fixture_events), labels(fixture_events[first])
    c, _, _ = model.choose_c(X[first], y)
    assert c != model.C_DEFAULT  # so a refit with the default would be caught
    p, note = regression(fixture_events)
    assert f"C={c}" in note
    assert (p == model.fit(X[first], y, c).predict_proba(X)[:, 1]).all()


def test_imputer_and_scaler_are_fitted_on_the_fitted_rows_only(fixture_events):
    X, y = features(fixture_events), labels(fixture_events)
    pipe = model.fit(X.iloc[:20], y[:20], model.C_DEFAULT)
    assert pipe[0].statistics_[0] == pytest.approx(X["dist"].iloc[:20].median())
    assert pipe[1].mean_[0] == pytest.approx(X["dist"].iloc[:20].mean())


def test_regression_is_used_on_the_fixture(fixture_events):
    p, note = regression(fixture_events)
    assert note.startswith("logistic regression") and p.std() > 0
    assert ((0 <= p) & (p <= 1)).all()


def test_fit_ignores_the_second_half(fixture_events):
    changed = fixture_events.copy()
    changed.loc[changed["half"] == "2", "class"] = "Goal"
    first = (fixture_events["half"] == "1").to_numpy()
    assert (predict(changed)[0][first] == predict(fixture_events)[0][first]).all()


def quiet_first_half(events):
    quiet = events.copy()
    quiet.loc[(quiet["half"] == "1") & quiet["class"].isin(["Shot", "Goal"]), "class"] = "Pass"
    return quiet


def test_first_half_without_positives_uses_base_rate_zero(fixture_events, tmp_path):
    assert {e["p_shot"] for e in run(quiet_first_half(fixture_events), tmp_path)} == {0.0}


def test_missing_positions_in_the_first_half_are_filled(fixture_events):
    holes = fixture_events.copy()
    holes.loc[[0, 2], ["x_m", "y_m"]] = ""  # inside the fixture's 4-row tuning slice; all-blank is a shared test
    p, _ = regression(holes)
    assert np.isfinite(p).all()


def test_episodes_merge_same_team_attempts_within_the_window():
    from models.shot.report import episodes
    events = pd.concat([
        rows(("Shot", "A"), ("Pass", "B"), ("Shot", "A"),   # one A episode: second shot is 2 rows later
             *[("Pass", "B")] * 10, ("Goal", "A"),          # 11 rows after the last A shot: new episode
             ("Shot", "B")),                                # B's own episode
        rows(("Shot", "A"), half=2),                        # a new half starts a new episode
    ], ignore_index=True)
    assert episodes(events) == 4


def test_episodes_gap_of_exactly_window_rows_is_the_same_episode():
    from models.shot.report import episodes
    assert episodes(rows(("Shot", "A"), *[("Pass", "B")] * (WINDOW - 1), ("Shot", "A"))) == 1


def test_report_runs_on_the_fixture(fixture_events, tmp_path, capsys):
    from models.shot import report
    (tmp_path / "events.csv").write_text(FIXTURE.read_text())
    report.main(tmp_path)
    out = capsys.readouterr().out
    assert "Brier" in out and "distance" in out and "rough heuristic" in out
    assert "Shipped in shot.json: regression" in out


def test_report_scores_the_second_half_against_the_first_half_rate(fixture_events):
    from models.shot.report import score
    s = score(fixture_events)
    second = (fixture_events["half"] == "2").to_numpy()
    y = labels(fixture_events)[second]
    assert (len(s["y"]), s["y"].sum(), s["episodes"]) == (21, 17, 3) and (s["y"] == y).all()
    assert s["brier_model"] == pytest.approx(np.mean((regression(fixture_events)[0][second] - y) ** 2))
    assert s["brier_base"] == pytest.approx(np.mean((15 / 20 - y) ** 2))


def test_report_falls_back_to_the_baseline_when_regression_cannot_fit(fixture_events, tmp_path, capsys):
    from models.shot import report
    quiet_first_half(fixture_events).to_csv(tmp_path / "events.csv", index=False)
    report.main(tmp_path)
    assert "Shipped in shot.json: baseline" in capsys.readouterr().out


def test_distance_bins_keep_the_goal_centre_and_mark_unknown():
    from models.shot.report import distance_bins
    assert list(distance_bins(np.array([0.0, 20.0, 20.1, np.nan]))) == ["0-20 m", "0-20 m", "20-35 m", "unknown"]
