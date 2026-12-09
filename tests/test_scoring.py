"""Scoring engine tests. These pin the engine's logic given the rule data in
scoring/rules.py; they do not prove the rule data matches the rulebooks."""

import pytest

from scoring import ADCC, ADCC_FINAL, IBJJF, SUB_ONLY, Event, ruleset_for_event, score_match


def E(t, kind, actor="A", **kw):
    return Event(t=t, kind=kind, actor=actor, held_s=kw.pop("held_s", 5.0), **kw)


# --- IBJJF -----------------------------------------------------------------

def test_ibjjf_point_values():
    events = [E(10, "takedown"), E(20, "guard_pass"), E(30, "mount"),
              E(40, "escape", "B"), E(50, "back_control"),
              E(60, "sweep", "B"), E(70, "knee_on_belly", "B")]
    r = score_match(events, IBJJF)
    assert r.score["A"]["points"] == 2 + 3 + 4 + 4
    assert r.score["B"]["points"] == 2 + 2
    assert (r.winner, r.method) == ("A", "points")


def test_ibjjf_pass_straight_to_mount_scores_both():
    r = score_match([E(10, "guard_pass"), E(11, "mount", via="guard_pass")], IBJJF)
    assert r.score["A"]["points"] == 7


def test_unstabilised_position_gives_ibjjf_advantage_and_nothing_in_adcc():
    ev = [E(400, "guard_pass", held_s=1.5)]
    assert score_match(ev, IBJJF).score["A"] == {"points": 0, "advantages": 1, "penalties": 0}
    assert score_match(ev, ADCC).score["A"] == {"points": 0, "advantages": 0, "penalties": 0}


def test_unknown_hold_time_is_trusted():
    assert score_match([E(10, "mount", held_s=None)], IBJJF).score["A"]["points"] == 4


def test_same_position_needs_a_change_before_rescoring():
    ev = [E(10, "mount"), E(20, "mount")]
    assert score_match(ev, IBJJF).score["A"]["points"] == 4
    ev = [E(10, "mount"), E(15, "escape", "B"), E(20, "mount")]
    assert score_match(ev, IBJJF).score["A"]["points"] == 8


def test_back_control_without_hooks_and_under_threat_score_nothing():
    ev = [E(10, "back_control", hooks=False),
          E(20, "sweep", "B", under_submission_threat=True)]
    r = score_match(ev, IBJJF)
    assert r.score["A"]["points"] == r.score["B"]["points"] == 0


def test_ibjjf_penalty_ladder():
    pens = [E(t, "penalty", "B") for t in (10, 20, 30)]
    r = score_match(pens, IBJJF)
    assert r.score["B"]["penalties"] == 3
    assert r.score["A"] == {"points": 2, "advantages": 1, "penalties": 0}
    r = score_match(pens + [E(40, "penalty", "B"), E(50, "mount", "B")], IBJJF)
    assert (r.winner, r.method, r.ended_at) == ("A", "disqualification", 40)
    assert r.score["B"]["points"] == 0  # nothing after the match ends


def test_ibjjf_tiebreak_order():
    r = score_match([E(10, "advantage", "B")], IBJJF)
    assert (r.winner, r.method) == ("B", "advantages")
    r = score_match([E(10, "penalty", "B")], IBJJF)
    assert (r.winner, r.method) == ("A", "fewer_penalties")
    r = score_match([], IBJJF)
    assert (r.winner, r.method) == (None, "referee_decision_needed")
    r = score_match([E(599, "decision", "B")], IBJJF)
    assert (r.winner, r.method) == ("B", "referee_decision")


def test_decision_does_not_override_the_score():
    r = score_match([E(10, "mount"), E(599, "decision", "B")], IBJJF)
    assert (r.winner, r.method) == ("A", "points")


def test_submission_ends_match_regardless_of_points():
    r = score_match([E(10, "mount"), E(20, "submission", "B"), E(30, "back_control")], IBJJF)
    assert (r.winner, r.method, r.ended_at) == ("B", "submission", 20)
    assert r.score["A"]["points"] == 4


# --- ADCC ------------------------------------------------------------------

def test_adcc_no_positive_points_in_first_half_but_penalties_count():
    ev = [E(100, "takedown"), E(200, "guard_pull", "B"), E(310, "guard_pass")]
    r = score_match(ev, ADCC)
    assert r.score["A"]["points"] == 3
    assert r.score["B"]["penalties"] == 1


def test_adcc_final_first_half_is_ten_minutes():
    r = score_match([E(500, "guard_pass")], ADCC_FINAL)
    assert r.score["A"]["points"] == 0
    assert score_match([E(700, "guard_pass")], ADCC_FINAL).score["A"]["points"] == 3


def test_adcc_values_and_clean_variants():
    ev = [E(310, "takedown"), E(320, "escape", "B"),
          E(330, "takedown", ends_past_guard=True), E(340, "mount"),
          E(350, "back_control"), E(360, "sweep", "B", ends_past_guard=True)]
    r = score_match(ev, ADCC)
    assert r.score["A"]["points"] == 2 + 4 + 2 + 3
    assert r.score["B"]["points"] == 4


def test_adcc_pass_straight_to_mount_scores_pass_only():
    r = score_match([E(310, "guard_pass"), E(311, "mount", via="guard_pass")], ADCC)
    assert r.score["A"]["points"] == 3


def test_adcc_negative_points_decide_on_net():
    ev = [E(310, "takedown"), E(320, "penalty", "A"), E(330, "penalty", "A"),
          E(340, "sweep", "B"), E(350, "escape", "A")]
    r = score_match(ev, ADCC)
    # A: 2 - 2 = 0, B: 2 - 0 = 2
    assert (r.winner, r.method) == ("B", "net_points")


def test_adcc_guard_pull_is_allowed_in_ibjjf():
    r = score_match([E(10, "guard_pull", "B")], IBJJF)
    assert r.score["B"]["penalties"] == 0


# --- Sub-only --------------------------------------------------------------

def test_sub_only_ignores_positions():
    r = score_match([E(10, "mount"), E(20, "back_control")], SUB_ONLY)
    assert r.score["A"]["points"] == 0
    assert (r.winner, r.method) == (None, "draw")
    r = score_match([E(10, "mount"), E(30, "submission")], SUB_ONLY)
    assert (r.winner, r.method) == ("A", "submission")


# --- Plumbing --------------------------------------------------------------

def test_reasons_and_score_snapshots_for_narration():
    r = score_match([E(10, "guard_pass", held_s=1.0), E(20, "guard_pass")], IBJJF)
    assert [s.reason for s in r.scored] == [
        "guard pass not held 3 s: advantage", "guard pass: 3 points"]
    assert r.scored[0].score_after["A"] == {"points": 0, "advantages": 1, "penalties": 0}


def test_ended_at_cuts_off_later_events():
    r = score_match([E(10, "mount"), E(700, "back_control")], IBJJF, ended_at=600)
    assert r.score["A"]["points"] == 4


def test_bad_events_rejected():
    with pytest.raises(ValueError):
        Event(t=0, kind="armbar", actor="A")
    with pytest.raises(ValueError):
        Event(t=0, kind="mount", actor="C")


@pytest.mark.parametrize("name, expected", [
    ("ADCC World Championship 2024", "adcc"),
    ("IBJJF Pan Ams 2023", "ibjjf"),
    ("No-Gi Worlds", "ibjjf"),
    ("EBI 22", "sub_only"),
    ("Tezos WNO 20: Night Of Champions", "sub_only"),
    ("POLARIS 31", "sub_only"),
    ("No-Gi Pan Championship", "ibjjf"),
    ("Pan No-Gi 2024", "ibjjf"),
    ("Japan Open", None),
    ("Some Local Open", None),
    (None, None),
])
def test_ruleset_for_event(name, expected):
    r = ruleset_for_event(name)
    assert (r.name if r else None) == expected


def test_ruleset_for_adcc_final():
    assert ruleset_for_event("ADCC 2024", final=True).name == "adcc_final"
