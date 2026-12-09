"""Rulesets as data.

Every value that drives scoring lives here, not in the engine, so a rule
change (or a correction once a value is checked against the official
rulebook) is a data edit. Values not yet checked against an official
rulebook are listed in each ruleset's `unverified` field.

Sources:
- IBJJF point values: long-standing IBJJF table (takedown 2, sweep 2,
  knee on belly 2, pass 3, mount 4, back 4), as in docs/PLAN.md 4.2.
  Penalty ladder and tie-break order: 2013 rulebook (6-2..6-4) plus
  secondary summaries. The official 2023 PDF was not retrievable.
- ADCC: FloGrappling, "ADCC Rules: Here's What To Know" (16 Aug 2024),
  https://flograppling.com/articles/12784957 - a journalist's summary of
  the ADCC rules, not the rulebook itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Event kinds that are positions (they need stabilising and can repeat).
POSITION_KINDS = frozenset({"takedown", "sweep", "reversal", "guard_pass",
                            "knee_on_belly", "mount", "back_control"})


@dataclass(frozen=True)
class Ruleset:
    name: str
    # Points per position kind. A kind missing here scores 0.
    points: dict[str, int] = field(default_factory=dict)
    # Points when the move ends past the opponent's guard ("clean" in ADCC).
    clean_points: dict[str, int] = field(default_factory=dict)
    stabilize_s: float = 3.0
    # IBJJF: reaching a scoring position without stabilising it earns an advantage.
    advantages: bool = False
    # Whether mount / knee on belly reached straight from a pass also score.
    score_position_after_pass: bool = True
    back_control_needs_hooks: bool = True
    # "ladder": IBJJF escalation; "negative": each penalty is -1; "none".
    penalty_mode: str = "none"
    # Penalty number (1-based) -> consequence, for penalty_mode="ladder".
    penalty_ladder: dict[int, str] = field(default_factory=dict)
    guard_pull_is_penalty: bool = False
    # Positive points only count from this match time onward (ADCC first half).
    positive_points_from_s: float = 0.0
    regulation_s: float = 600.0
    overtimes_s: tuple[float, ...] = ()
    # Order of comparisons when time runs out, after which the referee decides.
    tiebreak: tuple[str, ...] = ("points",)
    unverified: tuple[str, ...] = ()

    @property
    def scores_points(self) -> bool:
        return bool(self.points)


IBJJF = Ruleset(
    name="ibjjf",
    points={"takedown": 2, "sweep": 2, "knee_on_belly": 2, "guard_pass": 3,
            "mount": 4, "back_control": 4},
    advantages=True,
    score_position_after_pass=True,
    penalty_mode="ladder",
    penalty_ladder={1: "warning", 2: "advantage_to_opponent",
                    3: "two_points_to_opponent", 4: "disqualification"},
    regulation_s=600.0,  # black belt adult; varies by belt and age
    tiebreak=("points", "advantages", "fewer_penalties"),
    unverified=(
        "penalty ladder (from 2013 rulebook and summaries)",
        "pass straight to mount scores both pass and mount",
        "advantage for an unstabilised scoring position",
        "reversal from under mount or side control scores nothing",
        "regulation length (varies by belt and age division)",
    ),
)

ADCC = Ruleset(
    name="adcc",
    points={"takedown": 2, "sweep": 2, "reversal": 2, "guard_pass": 3,
            "knee_on_belly": 2, "mount": 2, "back_control": 3},
    clean_points={"takedown": 4, "sweep": 4, "reversal": 4},
    advantages=False,
    score_position_after_pass=False,
    penalty_mode="negative",
    guard_pull_is_penalty=True,
    positive_points_from_s=300.0,
    regulation_s=600.0,
    overtimes_s=(300.0,),
    tiebreak=("net_points",),
    unverified=(
        "source is a 2024 FloGrappling summary, not the ADCC rulebook",
        "how negative points combine with positive points at the end",
        "overtime scoring (assumed cumulative with regulation)",
        "tie-break beyond points (assumed referee decision)",
    ),
)

# Finals, absolute finals and superfights: 20 min, no positive points in the
# first 10, up to two 10-minute overtimes.
ADCC_FINAL = Ruleset(**{**ADCC.__dict__, "name": "adcc_final",
                        "positive_points_from_s": 600.0, "regulation_s": 1200.0,
                        "overtimes_s": (600.0, 600.0)})

SUB_ONLY = Ruleset(
    name="sub_only",
    regulation_s=600.0,
    tiebreak=(),
    unverified=("overtime formats (EBI escape time, judges) are not modelled",),
)

RULESETS = {r.name: r for r in (IBJJF, ADCC, ADCC_FINAL, SUB_ONLY)}

# Lower-case substrings of an event name -> ruleset name. First match wins.
_EVENT_PATTERNS = (
    ("adcc", "adcc"),
    ("ebi", "sub_only"), ("eddie bravo invitational", "sub_only"),
    ("fight pass invitational", "sub_only"), ("ufc bjj", "sub_only"),
    ("craig jones invitational", "sub_only"), ("cji", "sub_only"),
    ("wno", "sub_only"), ("who's number one", "sub_only"), ("polaris", "sub_only"),
    ("ibjjf", "ibjjf"), ("pan am", "ibjjf"), ("pans", "ibjjf"),
    ("pan championship", "ibjjf"), ("pan no-gi", "ibjjf"), ("no-gi pan", "ibjjf"),
    ("mundial", "ibjjf"), ("world championship", "ibjjf"),
    ("brasileiro", "ibjjf"), ("european", "ibjjf"), ("no-gi worlds", "ibjjf"),
)


def ruleset_for_event(event_name: str | None, *, final: bool = False) -> Ruleset | None:
    """Pick a ruleset from an event name, or None when it isn't recognised."""
    if not isinstance(event_name, str) or not event_name:  # None, NaN from pandas, ""
        return None
    name = event_name.lower()
    for pattern, ruleset in _EVENT_PATTERNS:
        if pattern in name:
            if ruleset == "adcc" and final:
                return ADCC_FINAL
            return RULESETS[ruleset]
    return None
