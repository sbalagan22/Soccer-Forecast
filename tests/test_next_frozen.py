"""Frozen Model 2 functionality uses synthetic matches, never accuracy evidence."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from contracts import validate_events, validate_predictions
from contracts.validate import NEXT_KEYS
from models.next.matches import fingerprint, load_matches, load_plan, match_pairs

FIXTURE = Path(__file__).parent / "fixtures" / "events.csv"


@pytest.fixture
def dataset(tmp_path):
    """Distinct synthetic matches retain the shared fixture's missing positions."""
    source = validate_events(FIXTURE)
    plan = {"schema_version": 1, "data_kind": "synthetic", "source": {"dataset": "shared fixture"},
            "train": {}, "tune": {}, "test": {}}
    for i, (role, match_id) in enumerate([
        ("train", "train-a"), ("train", "train-b"),
        ("tune", "tune-a"), ("test", "test-a"), ("test", "test-b"),
    ]):
        events = source.copy()
        # These are fixture variants, not separate real matches.
        events["time_ms"] = (events["time_ms"].astype(int) + i * 10).astype(str)
        if i % 2:
            events["class"] = events["class"].replace({"Pass": "Drive", "Drive": "Pass"})
        events.to_csv(tmp_path / f"{match_id}.csv", index=False)
        plan[role][match_id] = f"{match_id}.csv"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def test_plan_has_stable_disjoint_ids_and_resolves_relative_paths(dataset):
    plan = load_plan(dataset)
    assert list(plan["train"]) == ["train-a", "train-b"]
    assert plan["train"]["train-a"] == dataset.parent / "train-a.csv"
    matches = load_matches(plan, "train")
    assert set(matches) == {"train-a", "train-b"}
    pairs = match_pairs(matches, "class_third")
    assert len(pairs) == 2 * (41 - 2)
    # IDs restart in each match; each match's halves are paired independently.
    from models.next.model import build_pairs
    assert pairs == sum((build_pairs(events) for events in matches.values()), [])


@pytest.mark.parametrize("problem", ["overlap", "demo", "empty", "path_alias", "kind", "version"])
def test_bad_split_plan_rejected_before_fitting(dataset, problem):
    plan = json.loads(dataset.read_text())
    if problem == "overlap":
        plan["test"]["train-a"] = "test-a.csv"
    elif problem == "demo":
        plan["test"]["117092"] = "test-a.csv"
    elif problem == "empty":
        plan["tune"] = {}
    elif problem == "path_alias":
        plan["test"]["test-a"] = "train-a.csv"
    elif problem == "kind":
        plan["data_kind"] = "unknown"
    else:
        plan["schema_version"] = 2
    dataset.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        load_plan(dataset)


def test_fingerprint_normalizes_csv_line_endings_and_missing_values(dataset, tmp_path):
    original = validate_events(dataset.parent / "train-a.csv")
    path = tmp_path / "copy.csv"
    original.to_csv(path, index=False, lineterminator="\r\n")
    assert fingerprint(validate_events(path)) == fingerprint(original)


def test_missing_matches_are_reported_together_with_ids(dataset):
    plan = load_plan(dataset)
    (dataset.parent / "train-a.csv").unlink()
    (dataset.parent / "train-b.csv").unlink()
    with pytest.raises(ValueError, match="train-a.*train-b"):
        load_matches(plan, "train")


def test_frozen_training_uses_only_train_counts_and_tunes_on_whole_tune_matches(dataset, monkeypatch):
    from math import log
    from models.next.artifact import restore_models
    from models.next.frozen import train_frozen
    from models.next.model import ALPHAS, fit, predict

    plan = load_plan(dataset)
    expected_matches = load_matches(plan, "train")
    tune_matches = load_matches(plan, "tune")
    # Test matches can be absent or invalid. Training must not open them at all.
    for path in plan["test"].values():
        path.write_text("not even a CSV")
    artifact = train_frozen(plan)
    assert artifact["data_kind"] == "synthetic"
    assert set(artifact["development"]["train"]) == {"train-a", "train-b"}
    assert artifact["test_match_ids"] == ["test-a", "test-b"]
    restored = restore_models(artifact)
    for approach, result in restored.items():
        expected = fit(match_pairs(expected_matches, approach))
        assert result["model"] == expected
        assert sum(sum(c.values()) for c in expected[1].values()) == 78
        if approach == "overall":
            assert result["alpha"] is None
        else:
            tuning = match_pairs(tune_matches, approach)
            losses = {a: -sum(log(predict(expected, s, a)[o]) for s, o in tuning) / len(tuning)
                      for a in ALPHAS}
            assert result["alpha"] == min(losses, key=losses.get)
            assert result["validation_losses"] == pytest.approx(losses)


def test_train_rejects_content_aliases_across_split_ids(dataset):
    from models.next.frozen import train_frozen

    plan = load_plan(dataset)
    plan["tune"]["tune-a"].write_bytes(plan["train"]["train-a"].read_bytes())
    with pytest.raises(ValueError, match="duplicate match content"):
        train_frozen(plan)


def test_saved_model_roundtrip_preserves_exact_predictions_and_provenance(dataset, tmp_path):
    from models.next.artifact import load_artifact, restore_models, save_artifact
    from models.next.frozen import infer_frozen, train_frozen

    plan = load_plan(dataset)
    artifact = train_frozen(plan)
    target = load_matches(plan, "test")["test-a"]
    before = copy.deepcopy(artifact)
    path = tmp_path / "saved" / "model.json"
    save_artifact(path, artifact)
    loaded = load_artifact(path)
    assert loaded == artifact
    assert restore_models(loaded) == restore_models(artifact)
    payload = infer_frozen(loaded, "test-a", target)
    assert payload == infer_frozen(artifact, "test-a", target)
    validate_predictions(payload, target, "next")
    assert all(not entry["in_sample"] for entry in payload["predictions"])
    assert all(set(entry["probs"]) == set(NEXT_KEYS) for entry in payload["predictions"])
    assert artifact == before


@pytest.mark.parametrize("cut", [1, 3, 20, 36])
def test_frozen_inference_is_identical_when_future_rows_in_either_half_removed(dataset, monkeypatch, cut):
    from models.next.frozen import infer_frozen, train_frozen

    plan = load_plan(dataset)
    artifact = train_frozen(plan)
    target = load_matches(plan, "test")["test-a"]

    def forbidden(*args, **kwargs):
        pytest.fail("frozen inference must never fit or tune")

    monkeypatch.setattr("models.next.frozen.fit", forbidden)
    monkeypatch.setattr("models.next.frozen.train_frozen", forbidden)
    full = infer_frozen(artifact, "test-a", target)
    short = infer_frozen(artifact, "test-a", target.iloc[:cut])
    assert short["predictions"] == full["predictions"][:cut]
    changed = target.copy()
    changed.loc[changed.index[cut:], "class"] = "Goal"
    assert infer_frozen(artifact, "test-a", changed)["predictions"][:cut] == full["predictions"][:cut]


@pytest.mark.parametrize("alias", [False, True])
def test_inference_rejects_development_match_ids_or_renamed_content(dataset, alias):
    from models.next.frozen import infer_frozen, train_frozen

    plan = load_plan(dataset)
    artifact = train_frozen(plan)
    events = load_matches(plan, "train")["train-a"]
    with pytest.raises(ValueError, match="development match"):
        infer_frozen(artifact, "new-id" if alias else "train-a", events)


@pytest.mark.parametrize("problem", ["version", "outcomes", "feature", "alpha", "negative_count", "bool_count", "state", "duplicate_state", "provenance"])
def test_bad_artifacts_rejected(dataset, tmp_path, problem):
    from models.next.artifact import load_artifact
    from models.next.frozen import train_frozen

    artifact = train_frozen(load_plan(dataset))
    if problem == "version":
        artifact["artifact_version"] = 2
    elif problem == "outcomes":
        artifact["outcomes"].reverse()
    elif problem == "feature":
        artifact["features"]["third_boundary_m"] = 20
    elif problem == "alpha":
        artifact["approaches"]["class_third"]["alpha"] = 0
    elif problem == "provenance":
        artifact["development"]["train"]["train-a"]["pairs"] += 1
    else:
        states = artifact["approaches"]["class_third"]["states"]
        if problem == "duplicate_state":
            states.append(copy.deepcopy(states[0]))
        elif problem == "state":
            states[0]["state"] = ["Invalid", "mid"]
        else:
            outcome = next(iter(states[0]["counts"]))
            states[0]["counts"][outcome] = True if problem == "bool_count" else -1
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="artifact"):
        load_artifact(path)


def test_test_metrics_cover_all_pairs_both_halves_and_non_pass_drive(dataset, monkeypatch):
    from models.next.frozen import evaluate_frozen, infer_frozen, train_frozen
    from models.next.pipeline import score

    plan = load_plan(dataset)
    artifact = train_frozen(plan)
    # Frozen evaluation does not need to re-open development data.
    for role in ("train", "tune"):
        for path in plan[role].values():
            path.unlink()
    monkeypatch.setattr("models.next.frozen.fit", lambda *a: pytest.fail("evaluation refitted"))
    report = evaluate_frozen(artifact, plan)
    assert report["data_kind"] == "synthetic"
    assert report["match_count"] == 2
    assert report["event_pairs"] == 78
    assert set(report["per_match"]) == {"test-a", "test-b"}
    for match_id, events in load_matches(plan, "test").items():
        pairs = match_pairs({match_id: events}, "class_third")
        predictions = infer_frozen(artifact, match_id, events)["predictions"]
        # Exclude only each half's last prediction, not the first half itself.
        usable = [p["probs"] for p, a, b in zip(predictions, events.to_dict("records"),
                                                events.to_dict("records")[1:]) if a["half"] == b["half"]]
        actual = [outcome for _, outcome in pairs]
        expected = score(usable, actual)
        metrics = report["per_match"][match_id]["approaches"]["class_third"]
        assert metrics["log_loss"] == pytest.approx(expected["log_loss"])
        non_pass = [(p, o) for p, o in zip(usable, actual) if o.split("|")[0] not in ("Pass", "Drive")]
        assert metrics["non_pass_drive_rows"] == len(non_pass)
        assert metrics["non_pass_drive_top_1_accuracy"] == pytest.approx(
            sum(max(p, key=p.get) == o for p, o in non_pass) / len(non_pass))
        assert metrics["rows"] == 39
    for mode, metrics in report["approaches"].items():
        assert metrics["rows"] == 78
        assert metrics["log_loss"] == pytest.approx(sum(
            item["approaches"][mode]["log_loss"] for item in report["per_match"].values()) / 2)


def test_evaluation_refuses_changed_split_and_test_alias(dataset):
    from models.next.frozen import evaluate_frozen, train_frozen

    plan = load_plan(dataset)
    artifact = train_frozen(plan)
    changed = copy.deepcopy(plan)
    changed["test"] = {"unregistered": plan["test"]["test-a"]}
    with pytest.raises(ValueError, match="split"):
        evaluate_frozen(artifact, changed)
    plan["test"]["test-a"].write_bytes(plan["train"]["train-a"].read_bytes())
    with pytest.raises(ValueError, match="duplicate match content"):
        evaluate_frozen(artifact, plan)


def frozen_cli(*args):
    return subprocess.run([sys.executable, "-m", "models.next.frozen", *map(str, args)],
                          cwd=FIXTURE.parents[2], capture_output=True, text=True)


def test_frozen_cli_train_evaluate_infer_are_separate_and_keep_artifact_unchanged(dataset, tmp_path):
    artifact_path = tmp_path / "frozen.json"
    result = frozen_cli("train", dataset, artifact_path)
    assert result.returncode == 0, result.stderr
    assert "synthetic" in result.stdout
    original = artifact_path.read_bytes()
    report_path = tmp_path / "report.json"
    result = frozen_cli("evaluate", artifact_path, dataset, report_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(report_path.read_text())
    assert report["match_count"] == 2
    assert report["event_pairs"] == 78
    assert report["data_kind"] == "synthetic"
    assert "non_pass_drive" in result.stdout
    job = tmp_path / "new-job"
    job.mkdir()
    events = validate_events(dataset.parent / "test-a.csv")
    events.to_csv(job / "events.csv", index=False)
    result = frozen_cli("infer", artifact_path, "test-a", job)
    assert result.returncode == 0, result.stderr
    payload = json.loads((job / "predictions" / "next.json").read_text())
    validate_predictions(payload, events, "next")
    assert all(not p["in_sample"] for p in payload["predictions"])
    assert artifact_path.read_bytes() == original
    assert not list(tmp_path.rglob("*.tmp"))


def test_frozen_cli_missing_data_fails_clearly_without_artifact(dataset, tmp_path):
    (dataset.parent / "train-a.csv").unlink()
    output = tmp_path / "frozen.json"
    result = frozen_cli("train", dataset, output)
    assert result.returncode != 0
    assert "train-a" in result.stderr
    assert "Traceback" not in result.stderr
    assert not output.exists()


def test_frozen_cli_inference_needs_no_development_files_and_never_changes_existing_on_error(dataset, tmp_path):
    artifact_path = tmp_path / "frozen.json"
    assert frozen_cli("train", dataset, artifact_path).returncode == 0
    job = tmp_path / "job"
    job.mkdir()
    events = validate_events(dataset.parent / "test-a.csv")
    events.to_csv(job / "events.csv", index=False)
    for path in dataset.parent.glob("*-*.csv"):
        path.unlink()
    dataset.unlink()
    assert frozen_cli("infer", artifact_path, "test-a", job).returncode == 0
    output = job / "predictions" / "next.json"
    previous = output.read_bytes()
    result = frozen_cli("infer", artifact_path, "train-a", job)
    assert result.returncode != 0
    assert "development match" in result.stderr
    assert "Traceback" not in result.stderr
    assert output.read_bytes() == previous


def test_cli_refuses_to_overwrite_input_or_frozen_artifact(dataset, tmp_path):
    original = dataset.read_bytes()
    result = frozen_cli("train", dataset, dataset)
    assert result.returncode != 0
    assert dataset.read_bytes() == original
    artifact_path = tmp_path / "frozen.json"
    assert frozen_cli("train", dataset, artifact_path).returncode == 0
    original = artifact_path.read_bytes()
    result = frozen_cli("evaluate", artifact_path, dataset, artifact_path)
    assert result.returncode != 0
    assert artifact_path.read_bytes() == original


def test_evaluation_non_pass_drive_metric_unavailable_when_no_such_outcomes(dataset):
    from models.next.frozen import evaluate_frozen, train_frozen

    plan = load_plan(dataset)
    artifact = train_frozen(plan)
    for path in plan["test"].values():
        events = validate_events(path).assign(**{"class": "Pass"})
        events.to_csv(path, index=False)
    report = evaluate_frozen(artifact, plan)
    for result in report["approaches"].values():
        assert result["non_pass_drive_rows"] == 0
        assert result["non_pass_drive_top_1_accuracy"] is None


def test_json_duplicate_keys_are_rejected(dataset):
    dataset.write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_plan(dataset)


def test_aggregate_scores_weight_event_pairs_rather_than_matches(dataset):
    from models.next.frozen import evaluate_frozen, train_frozen

    plan = load_plan(dataset)
    artifact = train_frozen(plan)
    path = plan["test"]["test-b"]
    validate_events(path).iloc[:-5].to_csv(path, index=False)
    report = evaluate_frozen(artifact, plan)
    assert report["event_pairs"] == 39 + 34
    for mode, metrics in report["approaches"].items():
        first = report["per_match"]["test-a"]["approaches"][mode]
        second = report["per_match"]["test-b"]["approaches"][mode]
        for key in ("log_loss", "top_1_accuracy", "top_3_accuracy"):
            assert metrics[key] == pytest.approx((39 * first[key] + 34 * second[key]) / 73)


def test_inference_with_all_positions_and_actors_missing_is_valid(dataset):
    from models.next.frozen import infer_frozen, train_frozen

    plan = load_plan(dataset)
    artifact = train_frozen(plan)
    events = load_matches(plan, "test")["test-a"].assign(x_m="", y_m="", actor_id="")
    validate_predictions(infer_frozen(artifact, "test-a", events), events, "next")
