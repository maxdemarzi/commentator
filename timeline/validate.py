"""Validate timeline.v1 documents and score them.

`problems(doc)` returns every problem found: schema errors, then checks the
schema can't express (time order, overlaps, holders, vocabulary, and whether
the stored score matches what the scoring engine derives). `check(doc)` raises
when there are any. Call it at every boundary between pipeline stages.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path

import jsonschema

from scoring import RULESETS, Event, Ruleset, ruleset_for_event, score_match
from scoring.engine import KINDS as SCORING_KINDS

from .positions import CORE_POSITIONS, FINE_TO_CORE

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "timeline.v1.json"
_EVENT_FLAGS = ("held_s", "ends_past_guard", "via", "hooks", "under_submission_threat",
                "serious")


class TimelineError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("invalid timeline:\n  " + "\n  ".join(problems))
        self.problems = problems


@cache
def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@cache
def _validator() -> jsonschema.protocols.Validator:
    cls = jsonschema.validators.validator_for(schema())
    cls.check_schema(schema())
    return cls(schema(), format_checker=cls.FORMAT_CHECKER)


def pirata_vocabulary(data_dir: Path | None = None) -> frozenset[str]:
    """All pirata tag slugs plus starting_position classes."""
    from ingest.pirata_data import load_clips, load_tags
    kw = {"data_dir": data_dir} if data_dir else {}
    slugs = set(load_tags(**kw)["slug"])
    starts = load_clips(("train",), **kw)["starting_position_heuristic"].dropna()
    return frozenset(slugs | set(starts))


def _check_spans(spans: list[dict], label: str, duration: float | None,
                 out: list[str]) -> None:
    prev_end = None
    for i, s in enumerate(spans):
        where = f"{label}[{i}] ({s['start']:g}-{s['end']:g})"
        if s["end"] <= s["start"]:
            out.append(f"{where}: end must be after start")
        if duration is not None and s["end"] > duration:
            out.append(f"{where}: ends after the video ({duration:g} s)")
        if prev_end is not None and s["start"] < prev_end:
            out.append(f"{where}: overlaps or is out of order with the previous one")
        prev_end = max(prev_end or 0.0, s["end"])


def problems(doc: dict, vocab: frozenset[str] | None = None) -> list[str]:
    out = [f"schema: {'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
           for e in sorted(_validator().iter_errors(doc), key=lambda e: list(e.path))]
    if out:
        return out  # the semantic checks assume a schema-valid document

    duration = doc["match"].get("duration_s")
    _check_spans(doc.get("shots", []), "shots", duration, out)
    _check_spans(doc["positions"], "positions", duration, out)

    for i, p in enumerate(doc["positions"]):
        where = f"positions[{i}] ({p['position']})"
        role, required = CORE_POSITIONS[p["position"]]
        if required and p["holder"] is None:
            out.append(f"{where}: needs a holder")
        if role == "none" and p["holder"] is not None:
            out.append(f"{where}: nobody holds this position, holder must be null")
        fine = p.get("fine")
        if fine:
            if vocab is not None and fine not in vocab:
                out.append(f"{where}: fine label {fine!r} is not a pirata slug")
            core = FINE_TO_CORE.get(fine)
            if core and core != p["position"]:
                out.append(f"{where}: fine label {fine!r} belongs to {core}")

    prev_t = None
    for i, e in enumerate(doc["events"]):
        where = f"events[{i}] ({e['type']} at {e['t']:g})"
        if prev_t is not None and e["t"] < prev_t:
            out.append(f"{where}: out of time order")
        prev_t = e["t"]
        if duration is not None and e["t"] > duration:
            out.append(f"{where}: after the end of the video")
        if vocab is not None and e.get("detail") and e["detail"] not in vocab:
            out.append(f"{where}: detail {e['detail']!r} is not a pirata slug")

    if "score" in doc or "result" in doc:
        out.extend(_check_derived(doc))
    return out


def check(doc: dict, vocab: frozenset[str] | None = None) -> dict:
    found = problems(doc, vocab)
    if found:
        raise TimelineError(found)
    return doc


def resolve_ruleset(doc: dict) -> Ruleset | None:
    m = doc["match"]
    if m.get("ruleset"):
        return RULESETS[m["ruleset"]]
    return ruleset_for_event(m.get("event_name"))


def scoring_events(doc: dict) -> list[tuple[int, Event]]:
    """(index into doc['events'], scoring Event) for the events the engine uses."""
    out = []
    for i, e in enumerate(doc["events"]):
        if e["type"] not in SCORING_KINDS:
            continue  # leg_entry, submission_attempt, reset: narration only
        flags = {k: e[k] for k in _EVENT_FLAGS if k in e}
        out.append((i, Event(t=e["t"], kind=e["type"], actor=e["actor"], **flags)))
    return out


def score_timeline(doc: dict, rules: Ruleset | None = None) -> dict:
    """Return a copy of doc with per-event points and reasons, score and result."""
    rules = rules or resolve_ruleset(doc)
    if rules is None:
        raise ValueError("no ruleset: set match.ruleset or a recognisable match.event_name")
    doc = copy.deepcopy(doc)
    pairs = scoring_events(doc)
    index = {id(ev): i for i, ev in pairs}
    result = score_match([ev for _, ev in pairs], rules,
                         ended_at=doc["match"].get("duration_s"))
    for e in doc["events"]:
        e.pop("points", None)
        e.pop("reason", None)
    for s in result.scored:
        e = doc["events"][index[id(s.event)]]
        e["points"] = s.delta.get(s.event.actor, {}).get("points", 0)
        e["reason"] = s.reason
    doc["match"]["ruleset"] = rules.name
    doc["score"] = result.score
    doc["result"] = {"winner": result.winner, "method": result.method,
                     "ended_at": result.ended_at}
    return doc


def _check_derived(doc: dict) -> list[str]:
    try:
        expected = score_timeline(doc)
    except ValueError as exc:
        return [f"score/result present but cannot be derived: {exc}"]
    out = []
    for key in ("score", "result"):
        if key in doc and doc[key] != expected[key]:
            out.append(f"{key}: {doc[key]} does not match the scoring engine's {expected[key]}")
    return out
