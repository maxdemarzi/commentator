import copy
import json
from pathlib import Path

import pytest

from eval.dense import (constant_prediction, evaluate, event_counts, levenshtein, match_stats,
                        position_counts, runs)

EXAMPLE = Path(__file__).resolve().parent.parent / "schemas" / "examples" / "adcc_example.json"


@pytest.fixture
def gold():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def metrics(gold, pred):
    return {k: v["value"] for k, v in evaluate({"m": (gold, pred)}, boots=20)["metrics"].items()}


def test_perfect_prediction(gold):
    m = metrics(gold, copy.deepcopy(gold))
    assert m["position_acc"] == m["position_f1"] == m["holder_acc"] == 1.0
    assert m["edit_score"] == 100.0
    assert m["event_precision"] == m["event_recall"] == m["event_f1"] == 1.0
    assert m["score_exact"] == m["winner_acc"] == 1.0


def test_constant_baseline(gold):
    m = metrics(gold, constant_prediction(gold))
    # standing covers 0-95 s of 520 labelled seconds
    assert m["position_acc"] == pytest.approx(95 / 520)
    assert m["holder_acc"] is None  # only right on "standing", which has no holder
    assert m["event_recall"] == 0.0 and m["event_precision"] is None
    assert m["score_exact"] == 0.0


def test_wrong_holder_counts_against_holder_only(gold):
    pred = copy.deepcopy(gold)
    pred["positions"][3]["holder"] = "B"  # side control: right position, wrong athlete
    m = metrics(gold, pred)
    assert m["position_acc"] == 1.0
    assert m["holder_acc"] < 1.0


def test_unlabelled_prediction_is_wrong_and_unknown_gold_is_skipped(gold):
    pred = copy.deepcopy(gold)
    pred["positions"] = pred["positions"][:-1]  # nothing predicted for the back control
    assert metrics(gold, pred)["position_acc"] == pytest.approx(455 / 520)
    gold2 = copy.deepcopy(gold)
    gold2["positions"][-1]["position"] = "unknown"
    gold2["positions"][-1]["holder"] = None
    assert metrics(gold2, pred)["position_acc"] == 1.0


def test_event_tolerance_type_and_actor(gold):
    pred = copy.deepcopy(gold)
    pred["events"][1]["t"] += 1.5  # within 2 s
    assert event_counts(gold, pred)["tp"] == len(gold["events"])
    pred["events"][1]["t"] += 1.0  # now 2.5 s off
    assert event_counts(gold, pred)["tp"] == len(gold["events"]) - 1
    pred = copy.deepcopy(gold)
    pred["events"][2]["actor"] = "B"
    assert event_counts(gold, pred)["tp"] == len(gold["events"]) - 1


def test_each_prediction_matches_one_gold_event(gold):
    pred = copy.deepcopy(gold)
    pred["events"] = [pred["events"][1]]
    gold2 = copy.deepcopy(gold)
    gold2["events"].insert(2, {**gold["events"][1], "t": 331.0})  # two passes 1 s apart
    assert event_counts(gold2, pred)["tp"] == 1


def test_edit_score_penalises_fragmentation(gold):
    pred = copy.deepcopy(gold)
    mount = pred["positions"][4]  # 380-440
    pred["positions"][4:5] = [{**mount, "end": 400}, {**mount, "start": 400, "end": 402, "position": "side_control"},
                              {**mount, "start": 402}]
    m = metrics(gold, pred)
    assert m["position_acc"] > 0.99
    assert m["edit_score"] < 100


def test_score_only_for_point_rulesets(gold):
    gold["match"]["ruleset"] = "sub_only"
    assert match_stats(gold, copy.deepcopy(gold))["sc"] == {}
    assert metrics(gold, copy.deepcopy(gold))["score_exact"] is None


def test_helpers():
    assert runs([1, 1, 2, 2, 1]) == [1, 2, 1]
    assert levenshtein(list("kitten"), list("sitting")) == 3
    assert levenshtein([], [1, 2]) == 2


def test_bootstrap_ci_brackets_value(gold):
    pred = copy.deepcopy(gold)
    pred["positions"][3]["position"] = "mount"
    other = copy.deepcopy(gold)
    r = evaluate({"a": (gold, pred), "b": (other, copy.deepcopy(other))}, boots=50)
    v = r["metrics"]["position_acc"]
    assert v["ci95"][0] <= v["value"] <= v["ci95"][1]
    assert r["matches"] == 2


def test_position_counts_grid(gold):
    c = position_counts(gold, gold, hz=1.0)["c"]
    assert c["n"] == 520
