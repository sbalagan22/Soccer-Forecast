"""Versioned JSON counts and provenance; loading never executes code or fits data."""
from collections import Counter
import math
import re

from contracts import CLASSES
from contracts.validate import NEXT_KEYS
from .matches import DEMO_ID, read_json, reject_aliases
from .model import ALPHAS, APPROACHES, THIRD_BOUNDARY
from .pipeline import write_json

FEATURES = {"state": "current_class_and_pitch_third", "third_boundary_m": THIRD_BOUNDARY,
            "missing_position": "unk", "position_direction": "acting_team_attacks_positive_x"}


def pack_models(trained):
    return {
        mode: {"alpha": result["alpha"],
               "validation_losses": {str(a): loss for a, loss in result["validation_losses"].items()},
               "states": [{"state": list(state) if isinstance(state, tuple) else state,
                           "counts": dict(counts)}
                          for state, counts in result["model"][1].items()]}
        for mode, result in trained.items()
    }


def _require(condition, message):
    if not condition:
        raise ValueError(f"invalid next artifact: {message}")


def _development(artifact):
    seen, descriptions = set(), {}
    for role in ("train", "tune"):
        matches = artifact["development"][role]
        _require(isinstance(matches, dict) and bool(matches), f"missing {role} provenance")
        for match_id, info in matches.items():
            _require(isinstance(match_id, str) and bool(match_id.strip()) and match_id not in seen
                     and match_id != DEMO_ID, "development IDs overlap or include demo")
            seen.add(match_id)
            _require(isinstance(info["events_sha256"], str)
                     and re.fullmatch(r"[0-9a-f]{64}", info["events_sha256"]), "bad match fingerprint")
            _require(type(info["events"]) is int and type(info["pairs"]) is int
                     and 0 < info["pairs"] < info["events"], "bad event/pair counts")
            descriptions[match_id] = info
    reject_aliases(descriptions)
    test_ids = artifact["test_match_ids"]
    _require(isinstance(test_ids, list) and bool(test_ids)
             and all(isinstance(i, str) and bool(i.strip()) for i in test_ids), "missing test IDs")
    _require(len(set(test_ids)) == len(test_ids) and not (set(test_ids) & (seen | {DEMO_ID})),
             "test IDs overlap development/demo")


def restore_models(artifact):
    """Validate counts/semantics and recover the existing predict() model format."""
    try:
        _require(isinstance(artifact, dict) and type(artifact.get("artifact_version")) is int
                 and artifact["artifact_version"] == 1 and artifact.get("model") == "next",
                 "need artifact_version 1 and model next")
        _require(artifact["outcomes"] == NEXT_KEYS and artifact["features"] == FEATURES,
                 "incompatible outcomes or feature definition")
        _require(artifact["data_kind"] in ("real", "synthetic")
                 and isinstance(artifact["source"], dict), "missing data kind/source")
        _development(artifact)
        expected_pairs = sum(info["pairs"] for info in artifact["development"]["train"].values())
        _require(set(artifact["approaches"]) == set(APPROACHES), "need all three approaches")
        restored, common_total = {}, None
        for mode in APPROACHES:
            encoded = artifact["approaches"][mode]
            alpha = encoded["alpha"]
            losses = encoded["validation_losses"]
            if mode == "overall":
                _require(alpha is None and losses == {}, "overall must use the prior directly")
            else:
                _require(type(alpha) is int and alpha in ALPHAS, "bad smoothing alpha")
                _require(isinstance(losses, dict) and set(losses) == {str(a) for a in ALPHAS}
                         and all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                                 for v in losses.values()), "bad tuning losses")
                _require(alpha == min(ALPHAS, key=lambda a: losses[str(a)]), "alpha is not tuning winner")
            states, total = {}, Counter()
            _require(isinstance(encoded["states"], list) and bool(encoded["states"]), "missing states")
            for item in encoded["states"]:
                state = item["state"]
                if mode == "overall":
                    valid = state is None
                elif mode == "class":
                    valid = isinstance(state, str) and state in CLASSES
                else:
                    valid = (isinstance(state, list) and len(state) == 2 and state[0] in CLASSES
                             and state[1] in ("def", "mid", "att", "unk"))
                    if valid:
                        state = tuple(state)
                _require(valid, "unknown state")
                _require(state not in states, "duplicate state")
                counts = item["counts"]
                _require(isinstance(counts, dict) and bool(counts) and set(counts) <= set(NEXT_KEYS)
                         and all(type(n) is int and n > 0 for n in counts.values()), "invalid counts")
                states[state] = Counter(counts)
                total.update(counts)
            _require(sum(total.values()) == expected_pairs, "counts disagree with training provenance")
            _require(common_total is None or total == common_total, "approach outcome counts disagree")
            common_total = total
            prior = {outcome: (total[outcome] + 1) / (expected_pairs + len(NEXT_KEYS))
                     for outcome in NEXT_KEYS}
            restored[mode] = {"model": (prior, states), "alpha": alpha,
                              "validation_losses": {int(a): loss for a, loss in losses.items()}}
        return restored
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"invalid next artifact: malformed structure ({error})") from error


def save_artifact(path, artifact):
    restore_models(artifact)
    write_json(path, artifact)


def load_artifact(path):
    try:
        artifact = read_json(path)
        restore_models(artifact)
        return artifact
    except ValueError as error:
        raise ValueError(f"cannot load next artifact: {error}") from error
