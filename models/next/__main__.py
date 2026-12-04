"""Run with: python -m models.next <job_dir>."""
import argparse
from pathlib import Path
import sys

from contracts import validate_events
from .model import train
from .pipeline import evaluate, make_predictions, write_json


def main():
    parser = argparse.ArgumentParser(description="Train Model 2 on half 1 and score half 2.")
    parser.add_argument("job_dir", type=Path, help="directory containing events.csv")
    args = parser.parse_args()
    source = args.job_dir / "events.csv"
    output = args.job_dir / "predictions" / "next.json"
    try:
        events = validate_events(source)
        trained = train(events)
        payload = make_predictions(events, trained)
        report = evaluate(events, trained)
        write_json(output.with_name("next_report.json"), report)
        write_json(output, payload)
    except (OSError, ValueError) as error:
        print(f"next: check {source} and output directory: {error}", file=sys.stderr)
        return 1

    print(f"First-half pairs: {report['training_pairs']} "
          f"(tuning {report['tuning_train_pairs']}/{report['tuning_validation_pairs']}).")
    print("Second-half evaluation (terminal event excluded):")
    print("approach       alpha  rows  log_loss  top_1_accuracy  top_3_accuracy")
    for approach, metrics in report["approaches"].items():
        values = ["n/a" if metrics[key] is None else f"{metrics[key]:.6f}"
                  for key in ("log_loss", "top_1_accuracy", "top_3_accuracy")]
        print(f"{approach:<14} {str(metrics['alpha']):>5} {metrics['rows']:>5}  "
              + "  ".join(values))
    print(f"Wrote {len(payload['predictions'])} predictions to {output}")
    print(f"Per-outcome counts and hit rates: {output.with_name('next_report.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
