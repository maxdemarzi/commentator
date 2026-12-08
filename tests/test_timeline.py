import copy
import json
from pathlib import Path

import pytest

from timeline import (CORE_POSITIONS, FINE_TO_CORE, TimelineError, check, problems,
                      score_timeline, top_athlete)
from timeline.positions import ACTION_TO_EVENT

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "schemas" / "examples" / "adcc_example.json"


@pytest.fixture
def doc():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_is_valid(doc):
    assert problems(doc) == []


def test_scoring_the_example(doc):
    scored = score_timeline(doc)
    assert check(scored) is scored  # derived score passes its own consistency check
    assert scored["score"]["A"]["points"] == 3 + 2 + 3
    assert scored["score"]["B"]["penalties"] == 1  # guard pull
    assert scored["result"] == {"winner": "A", "method": "submission", "ended_at": 520}
    pass_event = scored["events"][1]
    assert (pass_event["points"], pass_event["reason"]) == (3, "guard pass: 3 points")
    assert "points" not in scored["events"][5]  # submission_attempt: narration only
    assert "score" not in doc  # the input is not modified


def test_hand_edited_score_is_rejected(doc):
    scored = score_timeline(doc)
    scored["score"]["A"]["points"] = 99
    assert any(p.startswith("score:") for p in problems(scored))


def test_schema_errors(doc):
    bad = copy.deepcopy(doc)
    bad["positions"][0]["position"] = "guard"
    bad["events"][0]["actor"] = "C"
    bad["extra"] = 1
    found = problems(bad)
    assert len(found) == 3 and all(p.startswith("schema:") for p in found)
    with pytest.raises(TimelineError):
        check(bad)


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d["positions"][1].update(start=90), "overlaps"),
    (lambda d: d["positions"][2].update(end=200), "end must be after start"),
    (lambda d: d["positions"][-1].update(end=700), "ends after the video"),
    (lambda d: d["positions"][3].update(holder=None), "needs a holder"),
    (lambda d: d["positions"][0].update(holder="A"), "holder must be null"),
    (lambda d: d["positions"][1].update(fine="mount"), "belongs to mount"),
    (lambda d: d["events"][2].update(t=10), "out of time order"),
])
def test_semantic_checks(doc, mutate, message):
    mutate(doc)
    assert any(message in p for p in problems(doc)), problems(doc)


def test_vocabulary_check(doc):
    vocab = frozenset({"single-leg-x-guard", "z-guard", "knee-cut-pass", "rear-naked-choke"})
    assert problems(doc, vocab) == []
    doc["events"][1]["detail"] = "made-up-pass"
    assert any("not a pirata slug" in p for p in problems(doc, vocab))


def test_ruleset_from_event_name(doc):
    doc["match"]["ruleset"] = None
    assert score_timeline(doc)["match"]["ruleset"] == "adcc"
    doc["match"]["event_name"] = "Local open"
    with pytest.raises(ValueError, match="no ruleset"):
        score_timeline(doc)


def test_top_athlete():
    assert top_athlete("mount", "A") == "A"
    assert top_athlete("half_guard", "B") == "A"
    assert top_athlete("turtle", "A") == "B"
    assert top_athlete("standing", None) is None
    assert top_athlete("leg_entanglement", "A") is None


def test_mappings_target_known_labels():
    assert set(FINE_TO_CORE.values()) <= set(CORE_POSITIONS)
    events = json.loads((REPO / "schemas" / "timeline.v1.json").read_text())[
        "$defs"]["event"]["properties"]["type"]["enum"]
    assert set(ACTION_TO_EVENT.values()) <= set(events)
    assert not set(FINE_TO_CORE) & set(ACTION_TO_EVENT)


def test_mappings_use_real_pirata_slugs():
    from timeline import pirata_vocabulary
    try:
        vocab = pirata_vocabulary()
    except FileNotFoundError:
        pytest.skip("pirata export not present")
    assert set(FINE_TO_CORE) - vocab == set()
    assert set(ACTION_TO_EVENT) - vocab == set()
    # every pirata starting_position class maps to a core position
    from ingest.pirata_data import load_clips
    starts = set(load_clips(("train",))["starting_position_heuristic"].dropna())
    assert starts - set(FINE_TO_CORE) == set()
