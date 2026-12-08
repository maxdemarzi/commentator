"""Deterministic scoring engine: events in, score timeline and result out.

The engine does not look at video. It takes the events that Phase 4.1 derives
from the position timeline (plus referee-type events: penalties, submissions,
disqualifications, decisions) and applies a Ruleset. Each scored event carries
a short reason, which narration (Phase 5) can quote.

Event kinds:
  positions:  takedown, sweep, reversal, guard_pass, knee_on_belly, mount,
              back_control
  neutral:    escape (ends a position, so the same position can score again)
  referee:    advantage, penalty, guard_pull, submission, disqualification,
              decision (the referee's pick when everything else is tied)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .rules import POSITION_KINDS, Ruleset

ATHLETES = ("A", "B")
REFEREE_KINDS = frozenset({"advantage", "penalty", "guard_pull", "submission",
                           "disqualification", "decision", "escape"})
KINDS = POSITION_KINDS | REFEREE_KINDS


def other(athlete: str) -> str:
    return "B" if athlete == "A" else "A"


@dataclass(frozen=True)
class Event:
    t: float
    kind: str
    actor: str  # who did it; for penalty/disqualification, who was penalised
    held_s: float | None = None  # how long the position was held; None = unknown
    ends_past_guard: bool = False
    via: str | None = None  # e.g. "guard_pass" for a mount reached straight from a pass
    hooks: bool = True  # back control only
    under_submission_threat: bool = False
    serious: bool = False  # penalty: serious foul, straight to disqualification

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown event kind {self.kind!r}")
        if self.actor not in ATHLETES:
            raise ValueError(f"actor must be 'A' or 'B', got {self.actor!r}")


@dataclass
class Tally:
    points: int = 0
    advantages: int = 0
    penalties: int = 0

    def as_dict(self) -> dict[str, int]:
        return {"points": self.points, "advantages": self.advantages,
                "penalties": self.penalties}


@dataclass(frozen=True)
class ScoredEvent:
    event: Event
    # Per-athlete changes, e.g. {"A": {"points": 3}}.
    delta: dict[str, dict[str, int]]
    reason: str
    score_after: dict[str, dict[str, int]]


@dataclass(frozen=True)
class MatchResult:
    ruleset: str
    score: dict[str, dict[str, int]]
    scored: list[ScoredEvent]
    winner: str | None  # None: draw, or a referee decision is still needed
    method: str  # submission, disqualification, points, advantages, ...
    ended_at: float | None


@dataclass
class _State:
    rules: Ruleset
    tally: dict[str, Tally] = field(default_factory=lambda: {a: Tally() for a in ATHLETES})
    last_position: tuple[str, str] | None = None  # (actor, kind) of the last position event
    scored: list[ScoredEvent] = field(default_factory=list)

    def record(self, ev: Event, delta: dict[str, dict[str, int]], reason: str) -> None:
        for athlete, changes in delta.items():
            t = self.tally[athlete]
            for key, value in changes.items():
                setattr(t, key, getattr(t, key) + value)
        self.scored.append(ScoredEvent(
            ev, delta, reason, {a: self.tally[a].as_dict() for a in ATHLETES}))


def _position(state: _State, ev: Event) -> None:
    r = state.rules
    repeat = state.last_position == (ev.actor, ev.kind)
    # Only a held position blocks rescoring; a brief attempt doesn't.
    if ev.held_s is None or ev.held_s >= r.stabilize_s:
        state.last_position = (ev.actor, ev.kind)
    name = ev.kind.replace("_", " ")

    if not r.scores_points:
        return state.record(ev, {}, f"{name}: no points under {r.name}")
    value = r.points.get(ev.kind, 0)
    if ev.ends_past_guard and ev.kind in r.clean_points:
        value = r.clean_points[ev.kind]
        name = f"clean {name}"
    if value == 0:
        return state.record(ev, {}, f"{name}: scores nothing under {r.name}")
    if repeat:
        return state.record(ev, {}, f"{name}: same position again without a change, not rescored")
    if ev.kind == "back_control" and r.back_control_needs_hooks and not ev.hooks:
        return state.record(ev, {}, "back control without hooks: no points")
    if ev.via == "guard_pass" and not r.score_position_after_pass:
        return state.record(ev, {}, f"{name} straight from a pass: only the pass scores")
    if ev.under_submission_threat:
        return state.record(ev, {}, f"{name} while under submission threat: no points")
    if ev.held_s is not None and ev.held_s < r.stabilize_s:
        if r.advantages:
            return state.record(ev, {ev.actor: {"advantages": 1}},
                                f"{name} not held {r.stabilize_s:g} s: advantage")
        return state.record(ev, {}, f"{name} not held {r.stabilize_s:g} s: no points")
    if ev.t < r.positive_points_from_s:
        return state.record(ev, {}, f"{name} before {r.positive_points_from_s:g} s: "
                                    "no positive points yet")
    state.record(ev, {ev.actor: {"points": value}}, f"{name}: {value} points")


def _penalty(state: _State, ev: Event, what: str) -> bool:
    """Apply a penalty. Returns True when it disqualifies the athlete."""
    r = state.rules
    if ev.serious:
        state.record(ev, {ev.actor: {"penalties": 1}}, f"{what}: serious foul, disqualified")
        return True
    if r.penalty_mode == "negative":
        state.record(ev, {ev.actor: {"penalties": 1}}, f"{what}: minus 1 point")
        return False
    if r.penalty_mode == "ladder":
        n = state.tally[ev.actor].penalties + 1
        step = r.penalty_ladder.get(n, "disqualification")
        delta = {ev.actor: {"penalties": 1}}
        if step == "advantage_to_opponent":
            delta[other(ev.actor)] = {"advantages": 1}
        elif step == "two_points_to_opponent":
            delta[other(ev.actor)] = {"points": 2}
        state.record(ev, delta, f"{what} (penalty {n}): {step.replace('_', ' ')}")
        return step == "disqualification"
    state.record(ev, {}, f"{what}: not penalised under {r.name}")
    return False


def _compare(rules: Ruleset, score: dict[str, Tally]) -> tuple[str | None, str]:
    a, b = score["A"], score["B"]
    for key in rules.tiebreak:
        if key == "points":
            va, vb = a.points, b.points
        elif key == "net_points":
            va, vb = a.points - a.penalties, b.points - b.penalties
        elif key == "advantages":
            va, vb = a.advantages, b.advantages
        elif key == "fewer_penalties":
            va, vb = -a.penalties, -b.penalties
        else:
            raise ValueError(f"unknown tiebreak {key!r}")
        if va != vb:
            return ("A" if va > vb else "B"), key
    return None, "tied"


def score_match(events: list[Event], rules: Ruleset, *,
                ended_at: float | None = None) -> MatchResult:
    """Score a match. Events are processed in time order; ties keep input order."""
    state = _State(rules)
    for ev in sorted(events, key=lambda e: e.t):
        if ended_at is not None and ev.t > ended_at:
            break
        if ev.kind in POSITION_KINDS:
            _position(state, ev)
        elif ev.kind == "escape":
            state.last_position = None
            state.record(ev, {}, "escape")
        elif ev.kind == "advantage":
            if rules.advantages:
                state.record(ev, {ev.actor: {"advantages": 1}}, "advantage")
            else:
                state.record(ev, {}, f"advantage: not used under {rules.name}")
        elif ev.kind == "guard_pull":
            if rules.guard_pull_is_penalty:
                if _penalty(state, ev, "guard pull"):
                    return _end(state, other(ev.actor), "disqualification", ev.t)
            else:
                state.record(ev, {}, "guard pull: allowed")
        elif ev.kind == "penalty":
            if _penalty(state, ev, "penalty"):
                return _end(state, other(ev.actor), "disqualification", ev.t)
        elif ev.kind == "submission":
            state.record(ev, {}, "submission")
            return _end(state, ev.actor, "submission", ev.t)
        elif ev.kind == "disqualification":
            state.record(ev, {}, "disqualified")
            return _end(state, other(ev.actor), "disqualification", ev.t)
        elif ev.kind == "decision":
            winner, method = _compare(rules, state.tally)
            if winner is None:
                state.record(ev, {}, "referee decision")
                return _end(state, ev.actor, "referee_decision", ev.t)
            state.record(ev, {}, "referee decision ignored: the score already decides")
    winner, method = _compare(rules, state.tally)
    if winner is None:
        method = "draw" if not rules.scores_points else "referee_decision_needed"
    return _end(state, winner, method, ended_at)


def _end(state: _State, winner: str | None, method: str, t: float | None) -> MatchResult:
    return MatchResult(state.rules.name,
                       {a: state.tally[a].as_dict() for a in ATHLETES},
                       state.scored, winner, method, t)
