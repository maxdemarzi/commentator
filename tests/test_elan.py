import pympi

from timeline.elan import from_eaf, position_values, to_eaf
from timeline.validate import problems

MATCH = {"source": "youtube:HJaHI9pUZX4", "duration_s": 90.0, "event_name": "Test GP", "ruleset": "ibjjf",
         "athletes": {"A": {"name": "Ann", "appearance": "black shorts"}, "B": {"name": "Bea", "appearance": None}}}


def draft():
    pos = [(0, 10, "unknown", None, None, 0.9), (10, 30, "standing", None, None, 0.8),
           (30, 55.5, "half_guard", "B", "deep-half-guard", 0.4), (55.5, 90, "mount", "A", None, 0.7)]
    return {"schema_version": "timeline.v1", "match": MATCH,
            "positions": [{"start": s, "end": e, "position": p, "holder": h, "fine": f, "confidence": c,
                           "source": "llm:test"} for s, e, p, h, f, c in pos],
            "events": [{"t": 30, "type": "guard_pull", "actor": "B", "detail": None, "source": "llm:test"},
                       {"t": 55, "type": "sweep", "actor": "A", "detail": "scissor-sweep", "source": "llm:test"},
                       {"t": 55, "type": "mount", "actor": "A", "detail": None, "source": "llm:test"}]}


def test_position_vocabulary_respects_holder_rules():
    v = position_values()
    assert "standing" in v and "standing A" not in v
    assert "mount A" in v and "mount" not in v
    assert {"leg_entanglement", "leg_entanglement A"} <= set(v)


def test_round_trip(tmp_path):
    d = draft()
    path = tmp_path / "m.eaf"
    to_eaf(d, None, [{"start": 28, "end": 40, "note": "Bea pulls half guard."}], ["scissor-sweep"]).to_file(str(path))
    back = from_eaf(pympi.Elan.Eaf(str(path)), MATCH)
    key = lambda p: (p["start"], p["end"], p["position"], p["holder"], p["fine"])  # noqa: E731
    assert [key(p) for p in back["positions"]] == [key(p) for p in d["positions"]]
    # same-second events are nudged 1 s apart so they fit on one tier
    assert [(e["t"], e["type"], e["detail"]) for e in back["events"]] == [
        (30, "guard_pull", None), (55, "sweep", "scissor-sweep"), (56, "mount", None)]
    assert all(p["source"] == "human:elan" for p in back["positions"])
    assert problems(back) == []
