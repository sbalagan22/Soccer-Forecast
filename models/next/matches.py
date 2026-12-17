"""Stable match identities and whole-match splits outside the shared CSV schema."""
import hashlib
import json
from pathlib import Path

from contracts import validate_events
from .model import build_pairs

ROLES = ("train", "tune", "test")
DEMO_ID = "117092"


def read_json(path):
    def unique_keys(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique_keys)


def load_plan(path):
    path = Path(path).resolve()
    plan = read_json(path)
    if (not isinstance(plan, dict) or type(plan.get("schema_version")) is not int
            or plan["schema_version"] != 1 or plan.get("data_kind") not in ("real", "synthetic")
            or not isinstance(plan.get("source"), dict)):
        raise ValueError("split plan needs schema_version 1, data_kind real/synthetic and source")
    seen_ids, seen_paths = set(), set()
    for role in ROLES:
        matches = plan.get(role)
        if not isinstance(matches, dict) or not matches:
            raise ValueError(f"split plan needs at least one {role} match")
        resolved = {}
        for match_id, filename in sorted(matches.items()):
            if not match_id.strip() or match_id != match_id.strip() or match_id in seen_ids:
                raise ValueError(f"match IDs must be stable and disjoint: {match_id!r}")
            if match_id == DEMO_ID:
                raise ValueError("117092 is demo/reference only, not fresh generalization evidence")
            if not isinstance(filename, str) or not filename:
                raise ValueError(f"missing CSV path for {match_id}")
            target = (path.parent / filename).resolve()
            if target in seen_paths:
                raise ValueError(f"CSV path reused for another match: {target}")
            seen_ids.add(match_id)
            seen_paths.add(target)
            resolved[match_id] = target
        plan[role] = resolved
    return plan


def load_matches(plan, role):
    missing = [f"{match_id}: {path}" for match_id, path in plan[role].items() if not path.is_file()]
    if missing:
        raise ValueError(f"missing {role} match CSVs: " + "; ".join(missing))
    matches = {match_id: validate_events(path) for match_id, path in plan[role].items()}
    for match_id, events in matches.items():
        if not build_pairs(events):
            raise ValueError(f"match {match_id} needs at least one within-half event pair")
    return matches


def fingerprint(events):
    canonical = events.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def match_pairs(matches, approach):
    return [pair for events in matches.values() for pair in build_pairs(events, approach)]


def describe_matches(matches):
    return {match_id: {"events_sha256": fingerprint(events), "events": len(events),
                       "pairs": len(build_pairs(events))}
            for match_id, events in matches.items()}


def reject_aliases(descriptions):
    seen = {}
    for match_id, info in descriptions.items():
        digest = info["events_sha256"]
        if digest in seen:
            raise ValueError(f"duplicate match content: {match_id} aliases {seen[digest]}")
        seen[digest] = match_id
