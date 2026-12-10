"""Round-trip timeline.v1 <-> ELAN (.eaf) for dense labelling (plan 0.4).

ELAN (https://archive.mpi.nl/tla/elan, free desktop app) is the labelling tool:
it shows the video above aligned tiers, and each tier has a drop-down
controlled vocabulary.

Tiers in the .eaf:
  athletes      read-only: who A and B are and what they wear.
  position      one annotation per segment, value "core holder", e.g.
                "half_guard B", "standing", "leg_entanglement A". No gaps needed:
                gaps import as nothing (unlabelled), not as a position.
  fine          child of position: optional pirata slug, e.g. "deep-half-guard".
  events        a 1 s annotation starting at the event time, value "type actor",
                e.g. "sweep A", "submission_attempt B".
  event_detail  child of events: optional pirata slug, e.g. "heel-hook".
  check         read-only hint: draft segments/events with low confidence.
  pirata        read-only hint: pirata's clip notes.

  uv run python -m timeline.elan export [--match ID ...] [--force]   # drafts -> data/dense/elan/*.eaf
  uv run python -m timeline.elan import [--match ID ...]             # *.eaf -> data/dense/gold/*.json

export never overwrites an .eaf (that is human work) unless --force.
import validates each timeline and writes nothing for a file with problems.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pympi

from timeline.positions import CORE_POSITIONS, FINE_TO_CORE

REPO = Path(__file__).resolve().parent.parent
DENSE = REPO / "data" / "dense"
PROPOSALS, ELAN, GOLD, ANCHORS = DENSE / "proposals", DENSE / "elan", DENSE / "gold", DENSE / "anchors"
VIDEO = REPO / "data" / "video" / "val"

EVENT_TYPES = ["takedown", "guard_pull", "sweep", "reversal", "guard_pass", "knee_on_belly",
               "mount", "back_control", "leg_entry", "submission_attempt", "submission",
               "escape", "reset", "advantage", "penalty", "disqualification", "decision"]
LOW_CONFIDENCE = 0.6
LANG = "eng"


def position_values() -> list[str]:
    out = []
    for pos, (role, required) in CORE_POSITIONS.items():
        if role != "none":
            out += [f"{pos} A", f"{pos} B"]
        if not required:
            out.append(pos)
    return out


def event_values() -> list[str]:
    return [f"{t} {a}" for t in EVENT_TYPES for a in "AB"]


def _ms(t: float) -> int:
    return int(round(t * 1000))


def _cv(eaf, cv_id: str, values: list[str]) -> None:
    eaf.add_controlled_vocabulary(cv_id)
    for i, v in enumerate(values):
        eaf.add_cv_entry(cv_id, f"{cv_id}_{i}", [(v, LANG, None)])


def to_eaf(doc: dict, video: Path | None, anchors: list[dict], vocab: list[str]) -> pympi.Elan.Eaf:
    eaf = pympi.Elan.Eaf(author="commentator")
    eaf.remove_tier("default")
    eaf.add_language(LANG, "http://cdb.iso.org/lg/CDB-00130975-001", "English (eng)")
    if video:
        eaf.add_linked_file(video.resolve().as_uri(), relpath=None, mimetype="video/mp4")

    _cv(eaf, "position", position_values())
    _cv(eaf, "fine", sorted(FINE_TO_CORE))
    _cv(eaf, "event", event_values())
    _cv(eaf, "slug", sorted(vocab))
    for lt, cv, constraint in (("position-lt", "position", None), ("fine-lt", "fine", "Symbolic_Association"),
                               ("event-lt", "event", None), ("slug-lt", "slug", "Symbolic_Association"),
                               ("text-lt", None, None)):
        eaf.add_linguistic_type(lt, constraints=constraint, timealignable=constraint is None,
                                param_dict={"LINGUISTIC_TYPE_ID": lt, "TIME_ALIGNABLE":
                                            "false" if constraint else "true", "GRAPHIC_REFERENCES": "false",
                                            **({"CONSTRAINTS": constraint} if constraint else {}),
                                            **({"CONTROLLED_VOCABULARY_REF": cv} if cv else {})})

    eaf.add_tier("position", ling="position-lt")
    eaf.add_tier("fine", ling="fine-lt", parent="position")
    eaf.add_tier("events", ling="event-lt")
    eaf.add_tier("event_detail", ling="slug-lt", parent="events")
    eaf.add_tier("athletes", ling="text-lt")
    eaf.add_tier("check", ling="text-lt")
    eaf.add_tier("pirata", ling="text-lt")

    for p in doc["positions"]:
        s, e = _ms(p["start"]), _ms(p["end"])
        value = p["position"] + (f" {p['holder']}" if p.get("holder") else "")
        eaf.add_annotation("position", s, e, value)
        if p.get("fine"):
            eaf.add_ref_annotation("fine", "position", (s + e) // 2, p["fine"])
        if p.get("confidence", 1) < LOW_CONFIDENCE:
            eaf.add_annotation("check", s, e, f"position conf {p['confidence']:.2f}")

    end = _ms(doc["match"].get("duration_s") or 1e9)
    who = doc["match"]["athletes"]
    eaf.add_annotation("athletes", 0, end, " | ".join(
        f"{k} = {who[k].get('name')}" + (f" ({who[k]['appearance']})" if who[k].get("appearance") else "")
        for k in "AB"))
    prev_end = -1
    for ev in doc["events"]:
        s = max(_ms(ev["t"]), prev_end)  # one tier can't overlap: nudge same-second events
        e = min(s + 1000, end)
        if e <= s:
            continue
        eaf.add_annotation("events", s, e, f"{ev['type']} {ev['actor']}")
        if ev.get("detail"):
            eaf.add_ref_annotation("event_detail", "events", (s + e) // 2, ev["detail"])
        prev_end = e

    prev_end = -1
    for a in sorted(anchors, key=lambda a: a["start"]):
        s, e = max(_ms(a["start"]), prev_end), _ms(a["end"])
        if e > s:
            eaf.add_annotation("pirata", s, e, a["note"])
            prev_end = e
    return eaf


def from_eaf(eaf: pympi.Elan.Eaf, match: dict, source: str = "human:elan") -> dict:
    """Read the human-corrected tiers back into timeline.v1 (hint tiers are ignored)."""
    def child_values(tier: str) -> dict[tuple[int, int], str]:
        if tier not in eaf.tiers:
            return {}
        return {(s, e): v.strip() for s, e, v, _ in eaf.get_ref_annotation_data_for_tier(tier) if v.strip()}

    fine, detail = child_values("fine"), child_values("event_detail")
    positions = []
    for s, e, v, *_ in sorted(eaf.get_annotation_data_for_tier("position")):
        pos, _, holder = v.strip().partition(" ")
        positions.append({"start": s / 1000, "end": e / 1000, "position": pos,
                          "fine": fine.get((s, e)), "holder": holder or None, "source": source})
    events = []
    for s, e, v, *_ in sorted(eaf.get_annotation_data_for_tier("events")):
        kind, _, actor = v.strip().partition(" ")
        events.append({"t": s / 1000, "type": kind, "actor": actor, "detail": detail.get((s, e)),
                       "source": source})
    return {"schema_version": "timeline.v1", "match": match, "positions": positions, "events": events,
            "provenance": {"generator": "timeline.elan import",
                           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "config": {"draft": "eval.dense_propose"}}}


def _matches(ids: list[str] | None) -> list[str]:
    have = sorted(p.stem for p in PROPOSALS.glob("*.json"))
    if ids:
        missing = set(ids) - set(have)
        if missing:
            sys.exit(f"no draft for: {sorted(missing)}")
        return ids
    return have


def main(argv: list[str] | None = None) -> int:
    from timeline.validate import pirata_vocabulary, problems

    ap = argparse.ArgumentParser(description="timeline.v1 <-> ELAN")
    ap.add_argument("direction", choices=["export", "import"])
    ap.add_argument("--match", action="append")
    ap.add_argument("--force", action="store_true", help="export: overwrite existing .eaf files")
    args = ap.parse_args(argv)
    vocab = pirata_vocabulary()
    bad = 0
    for yid in _matches(args.match):
        draft = json.loads((PROPOSALS / f"{yid}.json").read_text(encoding="utf-8"))
        eaf_path = ELAN / f"{yid}.eaf"
        if args.direction == "export":
            if eaf_path.exists() and not args.force:
                print(f"{yid}: {eaf_path.name} exists, skipped (--force to overwrite)")
                continue
            anchors_file = ANCHORS / f"{yid}.json"
            anchors = json.loads(anchors_file.read_text(encoding="utf-8"))["anchors"] if anchors_file.exists() else []
            video = VIDEO / f"{yid}.mp4"
            ELAN.mkdir(parents=True, exist_ok=True)
            to_eaf(draft, video if video.exists() else None, anchors, vocab).to_file(str(eaf_path))
            print(f"{yid}: wrote {eaf_path.relative_to(REPO)}")
        else:
            if not eaf_path.exists():
                continue
            doc = from_eaf(pympi.Elan.Eaf(str(eaf_path)), draft["match"])
            found = problems(doc, vocab)
            if found:
                bad += 1
                print(f"{yid}: {len(found)} problems, not written")
                for p in found[:10]:
                    print("   ", p)
                continue
            GOLD.mkdir(parents=True, exist_ok=True)
            (GOLD / f"{yid}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"{yid}: {len(doc['positions'])} segments, {len(doc['events'])} events -> gold")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
