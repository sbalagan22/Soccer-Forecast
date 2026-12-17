"""Kevin's Model 2 tests, using the shared fixture and contracts."""
from collections import Counter
import json
from math import log
from pathlib import Path
import subprocess
import sys

import pytest

from contracts import validate_events, validate_predictions
from contracts.validate import NEXT_KEYS
from models.next.model import build_pairs, fit, predict, state_for, train

FIXTURE = Path(__file__).parent / "fixtures" / "events.csv"


@pytest.fixture
def events():
    return validate_events(FIXTURE)


@pytest.mark.parametrize("x,third", [
    ("-52.5", "def"), ("-17.5001", "def"), ("-17.5", "mid"),
    ("0", "mid"), ("17.5", "mid"), ("17.5001", "att"),
    ("52.5", "att"), ("", "unk"), (None, "unk"), (float("nan"), "unk"),
])
def test_state_uses_current_class_and_third(x, third):
    row = {"class": "Pass", "x_m": x}
    assert state_for(row) == ("Pass", third)
    assert state_for(row, "class") == "Pass"
    assert state_for(row, "overall") is None


def test_pairs_never_cross_halftime_and_use_current_position(events):
    pairs = build_pairs(events)
    assert len(pairs) == len(events) - 2
    assert pairs[:3] == [
        (("Pass", "mid"), "Drive|same"),
        (("Drive", "mid"), "Pass|same"),
        (("Pass", "mid"), "High Pass|other"),
    ]
    assert (("Throw In", "unk"), "Pass|same") in pairs
    first = build_pairs(events[events["half"] == "1"])
    second = build_pairs(events[events["half"] == "2"])
    assert len(first) == 19
    assert len(second) == 20
    assert pairs == first + second


def test_fit_and_smoothing_match_spec_and_unseen_state_returns_prior():
    model = fit([(("Pass", "mid"), "Drive|same")] * 2)
    prior, counts = model
    assert prior["Drive|same"] == 3 / 26
    assert prior["Goal|other"] == 1 / 26
    assert counts == {("Pass", "mid"): Counter({"Drive|same": 2})}
    probs = predict(model, ("Pass", "mid"), 3)
    assert probs["Drive|same"] == (2 + 3 * 3 / 26) / 5
    assert probs["Goal|other"] == (3 / 26) / 5
    assert set(probs) == set(NEXT_KEYS)
    assert sum(probs.values()) == pytest.approx(1)
    assert all(0 < p < 1 for p in probs.values())
    assert predict(model, ("Goal", "unk"), 3) == prior
    assert predict(model, None, None) == prior


def test_empty_counts_use_uniform_prior():
    model = fit([])
    assert predict(model, ("Goal", "unk"), 1) == dict.fromkeys(NEXT_KEYS, 1 / 24)


def test_train_tunes_chronologically_then_refits_on_whole_first_half(events):
    trained = train(events)
    for approach, result in trained.items():
        pairs = build_pairs(events[events["half"] == "1"], approach)
        assert result["model"] == fit(pairs)
        if approach == "overall":
            assert result["alpha"] is None
            continue
        # 19 first-half pairs: 13 earlier pairs train, 6 later pairs validate.
        early = fit(pairs[:13])
        losses = {
            alpha: -sum(log(predict(early, s, alpha)[o]) for s, o in pairs[13:]) / 6
            for alpha in (1, 3, 10, 30, 100)
        }
        assert result["validation_losses"] == pytest.approx(losses)
        assert result["alpha"] == min(losses, key=losses.get)
        assert sum(sum(c.values()) for c in result["model"][1].values()) == 19


def test_second_half_cannot_change_training_or_alpha(events):
    expected = train(events)
    changed = events.copy()
    second = changed["half"] == "2"
    changed.loc[second, "class"] = "Goal"
    changed.loc[second, "team"] = "B"
    changed.loc[second, "x_m"] = "52.5"
    assert train(changed) == expected
    assert train(events[events["half"] == "1"]) == expected


def test_smallest_tunable_input_breaks_alpha_ties_deterministically(events):
    trained = train(events.iloc[:3])
    for approach in ("class", "class_third"):
        assert trained[approach]["alpha"] == 1
        assert len(set(trained[approach]["validation_losses"].values())) == 1


def test_too_few_first_half_pairs_has_actionable_error(events):
    with pytest.raises(ValueError, match="at least 3 first-half events"):
        train(events.iloc[:2])
    with pytest.raises(ValueError, match="at least 3 first-half events"):
        train(events[events["half"] == "2"])


def test_metrics_include_top_three_and_all_outcome_counts():
    from models.next.pipeline import score

    probs = dict.fromkeys(NEXT_KEYS, 0.1 / 21)
    probs.update({"Pass|same": 0.5, "Drive|same": 0.3, "Goal|other": 0.1})
    result = score([probs, probs], ["Pass|same", "Goal|other"])
    assert result["rows"] == 2
    assert result["log_loss"] == pytest.approx(-(log(0.5) + log(0.1)) / 2)
    assert result["top_1_accuracy"] == 0.5
    assert result["top_3_accuracy"] == 1
    assert set(result["per_outcome"]) == set(NEXT_KEYS)
    assert result["per_outcome"]["Pass|same"] == {
        "count": 1, "top_1_hits": 1, "top_1_accuracy": 1,
    }
    assert result["per_outcome"]["Goal|other"] == {
        "count": 1, "top_1_hits": 0, "top_1_accuracy": 0,
    }
    assert result["per_outcome"]["Shot|other"]["top_1_accuracy"] is None


def test_empty_scores_are_unavailable_and_lengths_must_match():
    from models.next.pipeline import score

    result = score([], [])
    assert result["rows"] == 0
    assert result["log_loss"] is None
    assert result["top_1_accuracy"] is None
    assert result["top_3_accuracy"] is None
    with pytest.raises(ValueError, match="same length"):
        score([], ["Pass|same"])


def test_predictions_cover_terminal_rows_and_evaluation_only_second_half(events):
    from models.next.pipeline import evaluate, make_predictions

    trained = train(events)
    payload = make_predictions(events, trained)
    validate_predictions(payload, events, "next")
    assert [p["in_sample"] for p in payload["predictions"]] == [True] * 20 + [False] * 21
    for prediction, row in zip(payload["predictions"], events.to_dict("records")):
        assert prediction["probs"] == predict(
            trained["class_third"]["model"], state_for(row), trained["class_third"]["alpha"],
        )
    report = evaluate(events, trained)
    assert report["training_pairs"] == 19
    assert report["tuning_train_pairs"] == 13
    assert report["tuning_validation_pairs"] == 6
    assert report["evaluation_half"] == 2
    for approach, result in report["approaches"].items():
        assert result["rows"] == 20
        assert sum(r["count"] for r in result["per_outcome"].values()) == 20
        assert result["alpha"] == trained[approach]["alpha"]
    # The exported full model scores reproduce its report on exactly the 20 labels.
    actual = [o for _, o in build_pairs(events[events["half"] == "2"])]
    expected_loss = -sum(
        log(p["probs"][o]) for p, o in zip(payload["predictions"][20:-1], actual)
    ) / 20
    assert report["approaches"]["class_third"]["log_loss"] == pytest.approx(expected_loss)


def test_first_half_only_still_predicts_but_has_no_evaluation(events):
    from models.next.pipeline import evaluate, make_predictions

    first = events[events["half"] == "1"]
    trained = train(first)
    validate_predictions(make_predictions(first, trained), first, "next")
    for result in evaluate(first, trained)["approaches"].values():
        assert result["rows"] == 0
        assert result["log_loss"] is None


def run_cli(job):
    return subprocess.run(
        [sys.executable, "-m", "models.next", str(job)],
        cwd=FIXTURE.parents[2], capture_output=True, text=True,
    )


def test_cli_writes_valid_full_precision_json_and_report(events, tmp_path):
    from models.next.pipeline import make_predictions

    events.to_csv(tmp_path / "events.csv", index=False)
    result = run_cli(tmp_path)
    assert result.returncode == 0, result.stderr
    payload = json.loads((tmp_path / "predictions" / "next.json").read_text())
    validate_predictions(payload, events, "next")
    assert payload == make_predictions(events, train(events))
    assert any(p != round(p, 6) for p in payload["predictions"][0]["probs"].values())
    report = json.loads((tmp_path / "predictions" / "next_report.json").read_text())
    assert report["approaches"]["class_third"]["rows"] == 20
    assert all(name in result.stdout for name in ("overall", "class", "class_third"))
    assert "log_loss" in result.stdout
    assert not list((tmp_path / "predictions").glob("*.tmp"))
    # Reruns replace the output successfully (also tests Windows file closing).
    assert run_cli(tmp_path).returncode == 0


@pytest.mark.parametrize("problem", ["missing", "invalid", "too_short"])
def test_cli_errors_preserve_existing_predictions(events, tmp_path, problem):
    output = tmp_path / "predictions"
    output.mkdir()
    (output / "next.json").write_text("previous output")
    if problem == "invalid":
        events.assign(team="C").to_csv(tmp_path / "events.csv", index=False)
    elif problem == "too_short":
        events.iloc[:2].to_csv(tmp_path / "events.csv", index=False)
    result = run_cli(tmp_path)
    assert result.returncode != 0
    assert "next:" in result.stderr
    assert "events.csv" in result.stderr or "at least 3 first-half events" in result.stderr
    assert "Traceback" not in result.stderr
    assert (output / "next.json").read_text() == "previous output"


def test_atomic_write_failure_keeps_previous_output_and_cleans_temp(tmp_path, monkeypatch):
    from models.next.pipeline import write_json

    target = tmp_path / "next.json"
    target.write_text("previous output")

    def fail_replace(source, destination):
        assert Path(source).parent == target.parent
        assert Path(destination) == target
        assert json.loads(Path(source).read_text()) == {"complete": True}
        raise OSError("replacement denied")

    monkeypatch.setattr("models.next.pipeline.os.replace", fail_replace)
    with pytest.raises(OSError, match="replacement denied"):
        write_json(target, {"complete": True})
    assert target.read_text() == "previous output"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["next.json"]
