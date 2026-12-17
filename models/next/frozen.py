"""Train, evaluate and infer with a frozen Model 2, split by whole match."""
from math import log

from contracts import validate_events
from .artifact import FEATURES, pack_models, restore_models
from .matches import describe_matches, fingerprint, load_matches, match_pairs, reject_aliases
from .model import ALPHAS, APPROACHES, fit, predict
from .pipeline import make_predictions, score


def _metrics(predictions, actual):
    result = score(predictions, actual)
    rare = [(p, o) for p, o in zip(predictions, actual) if o.split("|")[0] not in ("Pass", "Drive")]
    result["non_pass_drive_rows"] = len(rare)
    result["non_pass_drive_top_1_accuracy"] = (
        sum(max(p, key=p.get) == o for p, o in rare) / len(rare) if rare else None)
    return result


def _score_matches(matches, trained):
    per_match = {}
    for match_id, events in matches.items():
        metrics = {}
        for mode, result in trained.items():
            pairs = match_pairs({match_id: events}, mode)
            probs = [predict(result["model"], state, result["alpha"]) for state, _ in pairs]
            metrics[mode] = _metrics(probs, [outcome for _, outcome in pairs])
        per_match[match_id] = {"events": len(events), "approaches": metrics}
    aggregate = {}
    for mode, result in trained.items():
        pairs = match_pairs(matches, mode)
        probs = [predict(result["model"], state, result["alpha"]) for state, _ in pairs]
        aggregate[mode] = _metrics(probs, [outcome for _, outcome in pairs])
    return {"match_count": len(matches), "event_pairs": len(match_pairs(matches, "overall")),
            "approaches": aggregate, "per_match": per_match}


def train_frozen(plan):
    """Only train matches supply counts; only tune matches choose smoothing.

    Test paths are never opened. Counts remain frozen at the training fit;
    tuning matches are not folded back into the final counts.
    """
    training = load_matches(plan, "train")
    tuning = load_matches(plan, "tune")
    development = {"train": describe_matches(training), "tune": describe_matches(tuning)}
    reject_aliases({**development["train"], **development["tune"]})
    trained = {}
    for mode in APPROACHES:
        model = fit(match_pairs(training, mode))
        alpha, losses = None, {}
        if mode != "overall":
            pairs = match_pairs(tuning, mode)
            losses = {a: -sum(log(predict(model, state, a)[outcome])
                              for state, outcome in pairs) / len(pairs) for a in ALPHAS}
            alpha = min(losses, key=losses.get)
        trained[mode] = {"model": model, "alpha": alpha, "validation_losses": losses}
    artifact = {"artifact_version": 1, "model": "next", "data_kind": plan["data_kind"],
                "source": plan["source"], "outcomes": list(model[0]), "features": FEATURES.copy(),
                "development": development, "test_match_ids": list(plan["test"]),
                "approaches": pack_models(trained), "tuning_scores": _score_matches(tuning, trained)}
    restore_models(artifact)
    return artifact


def _reject_development_target(artifact, match_id, events):
    known = {**artifact["development"]["train"], **artifact["development"]["tune"]}
    if not isinstance(match_id, str) or not match_id.strip():
        raise ValueError("target needs a stable match ID")
    if match_id in known or fingerprint(events) in {info["events_sha256"] for info in known.values()}:
        raise ValueError(f"target {match_id} is a development match (ID or content alias)")


def infer_frozen(artifact, match_id, events):
    trained = restore_models(artifact)
    events = validate_events(events)
    _reject_development_target(artifact, match_id, events)
    return make_predictions(events, trained, in_sample=False)


def evaluate_frozen(artifact, plan):
    trained = restore_models(artifact)
    expected = {role: list(artifact["development"][role]) for role in ("train", "tune")}
    expected["test"] = artifact["test_match_ids"]
    if (any(list(plan[role]) != expected[role] for role in expected)
            or plan["data_kind"] != artifact["data_kind"] or plan["source"] != artifact["source"]):
        raise ValueError("evaluation split/source differs from the frozen training plan")
    testing = load_matches(plan, "test")
    descriptions = describe_matches(testing)
    reject_aliases({**artifact["development"]["train"], **artifact["development"]["tune"], **descriptions})
    return {"schema_version": 1, "model": "next", "data_kind": artifact["data_kind"],
            "source": artifact["source"], "split": expected, "test_matches": descriptions,
            "alphas": {mode: result["alpha"] for mode, result in trained.items()},
            **_score_matches(testing, trained)}


def _print_scores(report):
    print(f"Matches: {report['match_count']}; event pairs: {report['event_pairs']}")
    print("approach       log_loss  top_1  top_3  non_pass_drive_top_1")
    for mode, metrics in report["approaches"].items():
        values = ["n/a" if metrics[k] is None else f"{metrics[k]:.6f}" for k in (
            "log_loss", "top_1_accuracy", "top_3_accuracy", "non_pass_drive_top_1_accuracy")]
        print(f"{mode:<14} " + "  ".join(values))


def main():
    import argparse
    from pathlib import Path
    import sys

    from .artifact import load_artifact, save_artifact
    from .matches import load_plan
    from .pipeline import write_json

    parser = argparse.ArgumentParser(description="Frozen Model 2: whole-match train/tune/test splits.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="fit train matches, tune on development matches, save JSON")
    training.add_argument("manifest", type=Path)
    training.add_argument("artifact", type=Path)
    evaluation = commands.add_parser("evaluate", help="score only registered held-out test matches")
    evaluation.add_argument("artifact", type=Path)
    evaluation.add_argument("manifest", type=Path)
    evaluation.add_argument("report", type=Path)
    inference = commands.add_parser("infer", help="predict annotated target without fitting")
    inference.add_argument("artifact", type=Path)
    inference.add_argument("match_id")
    inference.add_argument("job_dir", type=Path, help="contains events.csv; writes predictions/next.json")
    args = parser.parse_args()
    try:
        if args.command == "train":
            plan = load_plan(args.manifest)
            inputs = [args.manifest, *[path for role in ("train", "tune", "test")
                                      for path in plan[role].values()]]
            if args.artifact.resolve() in {p.resolve() for p in inputs}:
                raise ValueError("artifact output must not overwrite a manifest or event CSV")
            artifact = train_frozen(plan)
            save_artifact(args.artifact, artifact)
            print(f"Saved frozen model to {args.artifact}; data_kind={artifact['data_kind']}")
            print("Training IDs:", ", ".join(artifact["development"]["train"]))
            print("Tuning IDs:", ", ".join(artifact["development"]["tune"]))
            print("Reserved test IDs (not read):", ", ".join(artifact["test_match_ids"]))
            print("Selected alphas:", {m: a["alpha"] for m, a in artifact["approaches"].items()})
            print("Tuning scores (not an independent test):")
            _print_scores(artifact["tuning_scores"])
        elif args.command == "evaluate":
            artifact = load_artifact(args.artifact)
            plan = load_plan(args.manifest)
            inputs = [args.artifact, args.manifest, *[path for role in ("train", "tune", "test")
                                                     for path in plan[role].values()]]
            if args.report.resolve() in {p.resolve() for p in inputs}:
                raise ValueError("report output must not overwrite the artifact, manifest or events")
            report = evaluate_frozen(artifact, plan)
            write_json(args.report, report)
            print(f"Held-out scores; data_kind={report['data_kind']}; full per-match report: {args.report}")
            _print_scores(report)
        else:
            artifact = load_artifact(args.artifact)
            source = args.job_dir / "events.csv"
            output = args.job_dir / "predictions" / "next.json"
            if output.resolve() == args.artifact.resolve():
                raise ValueError("prediction output must not overwrite the frozen artifact")
            events = validate_events(source)
            payload = infer_frozen(artifact, args.match_id, events)
            write_json(output, payload)
            print(f"Wrote {len(payload['predictions'])} frozen predictions to {output}; "
                  f"match_id={args.match_id}; model data_kind={artifact['data_kind']}; no fitting")
    except (OSError, ValueError) as error:
        print(f"frozen next: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
