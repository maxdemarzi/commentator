"""Core positions, what "holder" means for each, and pirata slug mappings.

Holder rule: the holder is the athlete in the role the position is named
after. In a guard it's the guard player (bottom). In side control, mount, knee
on belly, north-south and back control it's the athlete on top or behind. In
turtle it's the athlete turtled up. In a leg entanglement it's the athlete
attacking the legs (null when symmetric, e.g. 50/50). In a front headlock it's
the athlete holding the headlock.
"""

from __future__ import annotations

# core position -> (holder role, whether a holder is required)
# role: "bottom" = holder is underneath, "top" = holder is on top or behind,
# "none" = nobody holds it.
CORE_POSITIONS: dict[str, tuple[str, bool]] = {
    "standing": ("none", False),
    "closed_guard": ("bottom", True),
    "open_guard": ("bottom", True),
    "half_guard": ("bottom", True),
    "butterfly": ("bottom", True),
    "leg_entanglement": ("attacker", False),  # null for symmetric entanglements
    "side_control": ("top", True),
    "north_south": ("top", True),
    "knee_on_belly": ("top", True),
    "mount": ("top", True),
    "back_control": ("top", True),
    "turtle": ("bottom", True),
    "front_headlock": ("top", True),
    "scramble": ("none", False),
    "unknown": ("none", False),
}

GUARDS = frozenset({"closed_guard", "open_guard", "half_guard", "butterfly"})
DOMINANT_TOP = frozenset({"side_control", "north_south", "knee_on_belly", "mount",
                          "back_control"})


def top_athlete(position: str, holder: str | None) -> str | None:
    """Who is on top (or behind), when the position says so."""
    role, _ = CORE_POSITIONS[position]
    if holder is None or role in ("none", "attacker"):
        return None
    if role == "top":
        return holder
    return "B" if holder == "A" else "A"


# Pirata slugs (position tags and starting_position classes) -> core position.
# Slugs left out on purpose (not confidently one core position): arm-saddle,
# bear-trap, carnie, clamp, crab-ride, dead-orchard, dorsal, gift-wrap,
# hazelett, truck-position.
FINE_TO_CORE: dict[str, str] = {
    # standing
    "standing": "standing", "over-under-clinch": "standing",
    # closed guard family
    "closed-guard": "closed_guard", "rubber-guard": "closed_guard",
    "williams-guard": "closed_guard", "mission-control": "closed_guard",
    "new-york-position": "closed_guard", "chill-dog": "closed_guard",
    "new-jersey-position": "closed_guard", "crackhead-control": "closed_guard",
    # open guards
    "open-guard": "open_guard", "seated-open-guard": "open_guard",
    "collar-sleeve-guard": "open_guard", "de-la-riva-guard": "open_guard",
    "de-la-riva": "open_guard", "reverse-de-la-riva-guard": "open_guard",
    "reverse-de-la-riva": "open_guard", "lapel-guard": "open_guard",
    "lasso-guard": "open_guard", "spider-guard": "open_guard",
    "worm-guard": "open_guard", "k-guard": "open_guard", "x-guard": "open_guard",
    "single-leg-x-guard": "open_guard", "single-leg-x": "open_guard",
    # half guards
    "half-guard": "half_guard", "deep-half-guard": "half_guard",
    "z-guard": "half_guard", "half-butterfly": "half_guard",
    "electric-chair": "half_guard",
    # butterfly
    "butterfly-guard": "butterfly",
    # leg entanglements
    "ashi-garami": "leg_entanglement", "butterfly-ashi-garami": "leg_entanglement",
    "inside-ashi-garami": "leg_entanglement", "irimi-ashi-garami": "leg_entanglement",
    "outside-ashi-garami": "leg_entanglement", "saddle": "leg_entanglement",
    "fifty-fifty-guard": "leg_entanglement", "fifty-fifty": "leg_entanglement",
    "backside-fifty-fifty": "leg_entanglement", "false-reap": "leg_entanglement",
    # top positions
    "side-control": "side_control", "kesa-gatame": "side_control",
    "north-south": "north_south", "knee-on-belly": "knee_on_belly",
    "mount": "mount",
    "back-control": "back_control", "body-triangle": "back_control",
    "crucifix": "back_control",
    # other
    "turtle": "turtle", "scramble": "scramble",
}

# Pirata "position" tags that are really actions -> timeline event type.
ACTION_TO_EVENT: dict[str, str] = {
    "ankle-pick": "takedown", "double-leg-takedown": "takedown",
    "single-leg-takedown": "takedown", "hip-throw": "takedown",
    "kouchi-gari": "takedown", "osoto-gari": "takedown", "ouchi-gari": "takedown",
    "sumi-gaeshi": "takedown", "tomoe-nage": "takedown", "uchi-mata": "takedown",
    "snap-down": "takedown", "arm-drag": "takedown",
    "back-take": "back_control", "korean-back-take": "back_control",
    "back-attacks": "submission_attempt",
}

# Pirata tag category -> the event type its slugs describe as `detail`.
CATEGORY_TO_EVENT = {"pass": "guard_pass", "sweep": "sweep", "escape": "escape",
                     "submission": "submission_attempt"}

# Event types that may carry a submission slug as `detail`.
SUBMISSION_EVENTS = frozenset({"submission_attempt", "submission"})
