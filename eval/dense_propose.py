"""LLM-proposed position segments and events for the dense dev matches (plan 0.4).

A draft for a human to correct, not a label. For each dev match in
eval/dense_set.json:

  1. Extract one frame per second from the downloaded video (ffmpeg, 640x360 JPEG)
     into data/dense/frames/{id}/.
  2. Identity: Claude sees frames at the pirata anchor midpoints plus the anchor
     notes (which name the athletes) and describes how to tell A from B.
     A is the first name in the video title, B the second.
  3. Windows: 60 s at a time, in order, Claude labels position segments (core
     position, optional pirata fine slug, holder) and events. Each window gets
     the anchors that overlap it and the state at the end of the window before.
  4. Stitch: windows are cleaned (clipped, gaps filled, overlaps cut), merged
     and written as timeline.v1 to data/dense/proposals/{id}.json, checked with
     timeline.validate.

Raw window replies are kept in data/dense/proposals/{id}/, so reruns resume and
`--stitch-only` rebuilds the timelines without calling the API.

Dev matches only: the sealed dense test list is never read. Because the anchors
are pirata labels and the proposer is Claude, a later Claude-based pipeline must
not be scored on these drafts before a human has corrected them.

    uv run python -m eval.dense_propose --dry-run
    uv run python -m eval.dense_propose --match HJaHI9pUZX4      # smoke test
    uv run python -m eval.dense_propose                          # all 10 dev matches
    uv run python -m eval.dense_propose --stitch-only
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from timeline.positions import CORE_POSITIONS, FINE_TO_CORE

REPO = Path(__file__).resolve().parent.parent
SET = REPO / "eval" / "dense_set.json"
ANCHORS = REPO / "data" / "dense" / "anchors"
FRAMES = REPO / "data" / "dense" / "frames"
OUT = REPO / "data" / "dense" / "proposals"
VIDEO = REPO / "data" / "video" / "val"

FRAME_W, FRAME_H = 640, 360
PRICES = {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20}  # Opus 5.5, USD/M

POSITIONS = list(CORE_POSITIONS)
EVENT_TYPES = ["takedown", "guard_pull", "sweep", "reversal", "guard_pass", "knee_on_belly",
               "mount", "back_control", "leg_entry", "submission_attempt", "submission",
               "escape", "reset", "penalty"]

POSITION_HELP = """\
standing: both athletes on their feet (includes clinch, hand fighting, a shot in progress before anyone is down).
closed_guard: holder is on the bottom with legs locked around the opponent. holder = bottom athlete.
open_guard: holder is on the bottom or seated, legs engaged but not locked, not half guard (de la riva, spider, x-guard, single-leg-x, seated guard...). holder = guard player.
half_guard: holder on the bottom traps one of the opponent's legs (deep half, z-guard, knee shield...). holder = guard player.
butterfly: holder seated with both insteps hooked inside the opponent's thighs. holder = guard player.
leg_entanglement: legs entangled for leg locks (ashi garami, saddle/honey hole, 50/50, outside ashi...). holder = the athlete attacking the legs, null if symmetric (50/50 where both attack).
side_control: holder on top, chest to chest across the opponent, past the legs (includes kesa gatame). holder = top.
north_south: holder on top, head to the opponent's hips the other way. holder = top.
knee_on_belly: holder with a knee on the opponent's torso. holder = top.
mount: holder sitting on the opponent's torso, knees on the mat. holder = top.
back_control: holder behind the opponent with control (hooks, body triangle, seatbelt, crucifix), standing or on the ground. holder = the athlete behind.
turtle: holder on knees and elbows, opponent around them but without back control. holder = the turtled athlete. Wrestling referee's position: bottom wrestler = turtle holder.
front_headlock: holder controls the opponent's head from the front (snap down, front headlock, guillotine grip from the front while sprawled). holder = the athlete with the headlock.
scramble: fast transition with no settled position. holder null.
unknown: not live match footage (replay, slow motion, graphics, crowd, commentators, before the start, after the end), or you cannot see. holder null."""

EVENT_HELP = """\
takedown: actor brings the opponent from standing to the ground and lands on top or behind.
guard_pull: actor sits or jumps to guard from standing.
sweep: actor, starting in guard (bottom), ends on top.
reversal: actor, from a bottom position other than guard (turtle, mount bottom...), ends on top.
guard_pass: actor gets past the opponent's legs to side control, north-south, mount or knee on belly.
knee_on_belly / mount / back_control: actor reaches that position (put it at the moment it is reached).
leg_entry: actor enters a leg entanglement to attack the legs.
submission_attempt: actor locks in a real submission threat (not just a grip).
submission: the opponent taps or the referee stops it; actor = the winner.
escape: actor gets out of a bad position (back, mount, side control) or a submission.
reset: referee stops and restarts the athletes (stand-up, out of bounds). actor = the athlete who was on top or ahead; use A if unclear.
penalty: the referee clearly signals a penalty. actor = the penalised athlete."""


def system_prompt(tags) -> str:
    by_cat = collections.defaultdict(list)
    for slug, cat in zip(tags.slug, tags.category):
        by_cat[cat].append(slug)
    slugs = "\n".join(f"{cat}: {', '.join(sorted(v))}" for cat, v in sorted(by_cat.items()))
    fine = ", ".join(sorted(FINE_TO_CORE))
    return f"""You label grappling match video (BJJ and wrestling) for a commentary system.
You get frames sampled at 1 frame per second, each captioned with its time in seconds
from the start of the video. Athlete A and athlete B are defined in the request.

Positions (core labels, and who the "holder" is):
{POSITION_HELP}

Optional "fine" label for a position segment, only when you can see it clearly (else null):
{fine}

Events:
{EVENT_HELP}

Event "detail" is an optional technique slug from this list (else null):
{slugs}

How to label a window:
- Segments must cover the whole window in time order with no gaps or overlaps:
  the first starts at the window start, each starts where the previous ends,
  the last ends at the window end. Times are whole seconds.
- A segment is one position held by one holder. Start a new segment whenever the
  position or the holder changes. Short transitions (a few seconds) are scramble.
- Replays and slow-motion are unknown even if they show grappling: label only live action.
- Events happen at a time inside the window; one event per thing that happened.
- Hints from a human annotator's notes are given for some moments. They are
  reliable about what technique happened and who did it, but their clip times are
  approximate (they are cut around highlights). Trust the frames for timing.
- Give each segment and event a confidence from 0 to 1.
- end_state: one or two sentences on the position at the end of the window, who is
  where, and what is developing, for whoever labels the next window."""


SEGMENT = {
    "type": "object", "additionalProperties": False,
    "required": ["start", "end", "position", "fine", "holder", "confidence"],
    "properties": {
        "start": {"type": "integer"}, "end": {"type": "integer"},
        "position": {"type": "string", "enum": POSITIONS},
        "fine": {"anyOf": [{"type": "string", "enum": sorted(FINE_TO_CORE)}, {"type": "null"}]},
        "holder": {"anyOf": [{"type": "string", "enum": ["A", "B"]}, {"type": "null"}]},
        "confidence": {"type": "number"},
    },
}
EVENT = {
    "type": "object", "additionalProperties": False,
    "required": ["t", "type", "actor", "detail", "confidence"],
    "properties": {
        "t": {"type": "integer"},
        "type": {"type": "string", "enum": EVENT_TYPES},
        "actor": {"type": "string", "enum": ["A", "B"]},
        "detail": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "confidence": {"type": "number"},
    },
}
WINDOW_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["segments", "events", "end_state"],
    "properties": {"segments": {"type": "array", "items": SEGMENT},
                   "events": {"type": "array", "items": EVENT},
                   "end_state": {"type": "string"}},
}
IDENTITY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["A_appearance", "B_appearance", "how_to_tell"],
    "properties": {"A_appearance": {"type": "string"}, "B_appearance": {"type": "string"},
                   "how_to_tell": {"type": "string"}},
}


# ---------- frames ----------

def extract_frames(youtube_id: str) -> Path:
    out = FRAMES / youtube_id
    if (out / "done").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    video = VIDEO / f"{youtube_id}.mp4"
    # Frame k (file k+1) is the source frame nearest t = k seconds.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf",
                    f"fps=1,scale={FRAME_W}:{FRAME_H}", "-q:v", "4",
                    str(out / "%05d.jpg")], check=True)
    (out / "done").write_text("ok")
    return out


def frame_at(frames: Path, t: int) -> Path | None:
    p = frames / f"{t + 1:05d}.jpg"
    return p if p.exists() else None


def image_block(path: Path) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(path.read_bytes()).decode()}}


def n_frames(frames: Path) -> int:
    return len(list(frames.glob("*.jpg")))


# ---------- prompts ----------

def athletes_text(match: dict, identity: dict | None) -> str:
    a, b = match["athletes"]
    s = f"Athlete A: {a}. Athlete B: {b}."
    if identity:
        s += (f"\nA looks like: {identity['A_appearance']}\nB looks like: {identity['B_appearance']}"
              f"\nHow to tell them apart: {identity['how_to_tell']}")
    return s


def anchor_hints(anchors: list[dict], lo: int, hi: int) -> str:
    rows = [a for a in anchors if a["start"] < hi and a["end"] > lo]
    if not rows:
        return "No annotator notes for this window."
    return "Annotator notes overlapping this window:\n" + "\n".join(
        f"- clip ~{a['start']}-{a['end']}s: {a['note']}" for a in rows)


def identity_content(match: dict, anchors: list[dict], frames: Path, k: int = 8) -> list[dict]:
    mids = [(a["start"] + a["end"]) // 2 for a in anchors]
    step = max(1, len(mids) // k)
    blocks: list[dict] = []
    for t in mids[::step][:k]:
        p = frame_at(frames, t)
        if p:
            blocks += [{"type": "text", "text": f"t={t}s"}, image_block(p)]
    notes = "\n".join(f"- ~{a['start']}-{a['end']}s: {a['note']}" for a in anchors)
    blocks.append({"type": "text", "text":
        f"{athletes_text(match, None)}\nEvent: {match['event']}\n\n"
        f"Annotator notes for this match (they name the athletes):\n{notes}\n\n"
        "Using the frames and notes, describe how athlete A and athlete B look (clothing "
        "colours, gi or no-gi, build, hair, tattoos) and the most reliable way to tell "
        "them apart in these frames. If the notes don't let you decide who is who, say so."})
    return blocks


def window_content(match: dict, identity: dict, anchors: list[dict], frames: Path,
                   lo: int, hi: int, prev_state: str | None) -> list[dict]:
    blocks: list[dict] = []
    for t in range(lo, hi):
        p = frame_at(frames, t)
        if p:
            blocks += [{"type": "text", "text": f"t={t}s"}, image_block(p)]
    blocks.append({"type": "text", "text":
        f"{athletes_text(match, identity)}\nEvent: {match['event']} (ruleset: {match['ruleset']})\n\n"
        f"Window: {lo}s to {hi}s.\n"
        f"End of the previous window: {prev_state or 'this is the start of the video'}\n\n"
        f"{anchor_hints(anchors, lo, hi)}\n\n"
        f"Label this window: segments covering {lo}-{hi}s, events, end_state."})
    return blocks


# ---------- cleaning and stitching (pure) ----------

def clean_window(reply: dict, lo: int, hi: int, vocab: frozenset[str] | None = None) -> tuple[list, list]:
    """Clip, order, de-overlap and gap-fill one window's segments; tidy its events."""
    segs = []
    for s in sorted(reply.get("segments", []), key=lambda s: (s["start"], s["end"])):
        start, end = max(lo, s["start"]), min(hi, s["end"])
        if segs and start < segs[-1]["end"]:
            start = segs[-1]["end"]
        if end <= start:
            continue
        if segs and start > segs[-1]["end"]:
            segs[-1]["end"] = start  # gap: the previous position lasts until the next one
        pos, holder, fine = s["position"], s.get("holder"), s.get("fine")
        role, required = CORE_POSITIONS[pos]
        if role == "none":
            holder = None
        elif required and holder is None:
            pos, fine = "unknown", None
        if fine and FINE_TO_CORE.get(fine) != pos:
            fine = None
        segs.append({"start": start, "end": end, "position": pos, "fine": fine,
                     "holder": holder, "confidence": round(float(s.get("confidence", 0.5)), 2)})
    if not segs:
        segs = [{"start": lo, "end": hi, "position": "unknown", "fine": None, "holder": None,
                 "confidence": 0.0}]
    segs[0]["start"], segs[-1]["end"] = lo, hi

    events = []
    for e in sorted(reply.get("events", []), key=lambda e: e["t"]):
        if not lo <= e["t"] < hi:
            continue
        detail = e.get("detail")
        if detail and vocab is not None and detail not in vocab:
            detail = None
        events.append({"t": e["t"], "type": e["type"], "actor": e["actor"], "detail": detail,
                       "confidence": round(float(e.get("confidence", 0.5)), 2)})
    return segs, events


def merge_segments(segs: list[dict]) -> list[dict]:
    """Join neighbours with the same position, holder and fine label."""
    out: list[dict] = []
    for s in segs:
        p = out[-1] if out else None
        if p and p["end"] == s["start"] and all(p[k] == s[k] for k in ("position", "holder", "fine")):
            a, b = p["end"] - p["start"], s["end"] - s["start"]
            p["confidence"] = round((p["confidence"] * a + s["confidence"] * b) / (a + b), 2)
            p["end"] = s["end"]
        else:
            out.append(dict(s))
    return out


def to_timeline(match: dict, identity: dict | None, segs: list[dict], events: list[dict],
                duration: float, fps: float | None, source: str, config: dict) -> dict:
    a, b = match["athletes"]
    app = identity or {}
    return {
        "schema_version": "timeline.v1",
        "match": {
            "source": f"youtube:{match['youtube_id']}", "duration_s": duration,
            **({"fps": fps} if fps else {}),
            "event_name": match["event"], "ruleset": match["ruleset"],
            "athletes": {"A": {"name": a, "appearance": app.get("A_appearance")},
                         "B": {"name": b, "appearance": app.get("B_appearance")}},
        },
        "positions": [{**s, "source": source} for s in merge_segments(segs)],
        "events": [{**e, "source": source} for e in events],
        "provenance": {"generator": "eval.dense_propose",
                       "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "config": config},
    }


# ---------- API ----------

class Usage:
    def __init__(self):
        self.lock = threading.Lock()
        self.totals = collections.Counter()

    def add(self, u) -> None:
        with self.lock:
            self.totals.update({
                "input": u.input_tokens or 0, "output": u.output_tokens or 0,
                "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
                "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0, "calls": 1})

    def cost(self) -> float:
        return sum(self.totals[k] * PRICES[k] for k in PRICES) / 1e6


def ask(client, args, system: str, content: list[dict], schema: dict, usage: Usage) -> dict:
    for attempt in range(3):
        with client.beta.messages.stream(
            model=args.model, max_tokens=32000,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            thinking={"type": "adaptive"},
            output_config={"effort": args.effort, "format": {"type": "json_schema", "schema": schema}},
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            messages=[{"role": "user", "content": content}],
        ) as stream:
            msg = stream.get_final_message()
        usage.add(msg.usage)
        text = next((b.text for b in msg.content if b.type == "text"), None)
        if msg.stop_reason == "end_turn" and text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
        print(f"    retry {attempt + 1}: stop_reason={msg.stop_reason}", file=sys.stderr)
    raise RuntimeError("no valid reply after 3 attempts")


# ---------- driver ----------

def manifest() -> dict[str, dict]:
    rows = {}
    for line in (VIDEO / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows[r["youtube_id"]] = r
    return rows


def windows(duration: int, size: int) -> list[tuple[int, int]]:
    return [(lo, min(lo + size, duration)) for lo in range(0, duration, size)]


def stitch(match: dict, args, vocab, info: dict) -> dict:
    mdir = OUT / match["youtube_id"]
    identity = json.loads((mdir / "identity.json").read_text(encoding="utf-8"))
    duration = min(int(info["duration"]), n_frames(FRAMES / match["youtube_id"]))
    segs, events = [], []
    for lo, hi in windows(duration, args.window):
        reply = json.loads((mdir / f"w{lo:05d}.json").read_text(encoding="utf-8"))
        s, e = clean_window(reply, lo, hi, vocab)
        segs += s
        events += e
    source = f"llm:{args.model}"
    config = {"model": args.model, "effort": args.effort, "window_s": args.window, "fps_sampled": 1,
              "frame_size": f"{FRAME_W}x{FRAME_H}", "anchors": "pirata:note"}
    return to_timeline(match, identity, segs, events, float(duration), info.get("fps"), source, config)


def run_match(client, args, system: str, match: dict, info: dict, usage: Usage, stop) -> str:
    yid = match["youtube_id"]
    anchors = json.loads((ANCHORS / f"{yid}.json").read_text(encoding="utf-8"))["anchors"]
    frames = extract_frames(yid)
    duration = min(int(info["duration"]), n_frames(frames))
    mdir = OUT / yid
    mdir.mkdir(parents=True, exist_ok=True)

    ident_path = mdir / "identity.json"
    if not ident_path.exists():
        identity = ask(client, args, system, identity_content(match, anchors, frames),
                       IDENTITY_SCHEMA, usage)
        ident_path.write_text(json.dumps(identity, indent=2, ensure_ascii=False), encoding="utf-8")
    identity = json.loads(ident_path.read_text(encoding="utf-8"))

    prev = None
    for lo, hi in windows(duration, args.window):
        path = mdir / f"w{lo:05d}.json"
        if not path.exists():
            if stop.is_set():
                return "stopped"
            reply = ask(client, args, system,
                        window_content(match, identity, anchors, frames, lo, hi, prev), WINDOW_SCHEMA, usage)
            path.write_text(json.dumps(reply, indent=2, ensure_ascii=False), encoding="utf-8")
            if usage.cost() > args.max_cost:
                stop.set()
            print(f"  {yid} {lo}-{hi}s  {len(reply['segments'])} segs {len(reply['events'])} events"
                  f"  ~${usage.cost():.2f}", file=sys.stderr)
        prev = json.loads(path.read_text(encoding="utf-8"))["end_state"]
    return "ok"


def write_timeline(match: dict, args, vocab, info: dict) -> list[str]:
    from timeline.validate import problems
    doc = stitch(match, args, vocab, info)
    (OUT / f"{match['youtube_id']}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    return problems(doc, vocab)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--window", type=int, default=60, help="seconds (= frames) per request")
    ap.add_argument("--match", action="append", help="youtube id(s); default all dev matches")
    ap.add_argument("--concurrency", type=int, default=5, help="matches in parallel")
    ap.add_argument("--max-cost", type=float, default=40.0)
    ap.add_argument("--stitch-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    from ingest.pirata_data import load_tags
    from timeline.validate import pirata_vocabulary

    dev = json.loads(SET.read_text(encoding="utf-8"))["dev"]
    if args.match:
        unknown = set(args.match) - {m["youtube_id"] for m in dev}
        if unknown:
            sys.exit(f"not dev matches (test matches are never proposed): {sorted(unknown)}")
        dev = [m for m in dev if m["youtube_id"] in args.match]
    man = manifest()
    missing = [m["youtube_id"] for m in dev if m["youtube_id"] not in man]
    if missing:
        sys.exit(f"videos not downloaded: {missing}")
    info = {m["youtube_id"]: dict(man[m["youtube_id"]]) for m in dev}

    system = system_prompt(load_tags())
    vocab = pirata_vocabulary()
    if args.dry_run:
        print(system)
        secs = sum(int(i["duration"]) for i in info.values())
        img = FRAME_W * FRAME_H / 750
        print(f"\n--- {len(dev)} matches, {secs} s of video, ~{secs // args.window + len(dev)} windows; "
              f"~{secs * img / 1e6:.1f}M image tokens (~${secs * img * PRICES['input'] / 1e6:.0f} input) "
              f"+ thinking/output", file=sys.stderr)
        return 0

    if not args.stitch_only:
        import anthropic
        client = anthropic.Anthropic()
        usage, stop, started = Usage(), threading.Event(), time.time()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = {pool.submit(run_match, client, args, system, m, info[m["youtube_id"]], usage, stop):
                    m["youtube_id"] for m in dev}
            for f in as_completed(futs):
                try:
                    print(f"{futs[f]}: {f.result()}", file=sys.stderr)
                except Exception as e:  # keep the other matches going
                    print(f"{futs[f]}: failed: {e!r}", file=sys.stderr)
        t = usage.totals
        print(f"API: {t['calls']} calls, in {t['input']} out {t['output']} cache r/w "
              f"{t['cache_read']}/{t['cache_write']}, ~${usage.cost():.2f}, {time.time() - started:.0f}s",
              file=sys.stderr)

    bad = 0
    for m in dev:
        yid = m["youtube_id"]
        if not (OUT / yid / "identity.json").exists():
            continue
        try:
            found = write_timeline(m, args, vocab, info[yid])
        except FileNotFoundError as e:
            print(f"{yid}: incomplete ({Path(e.filename).name} missing)")
            continue
        doc = json.loads((OUT / f"{yid}.json").read_text(encoding="utf-8"))
        kinds = collections.Counter(p["position"] for p in doc["positions"])
        print(f"{yid}: {len(doc['positions'])} segments, {len(doc['events'])} events, "
              f"{'valid' if not found else f'{len(found)} problems'}  {dict(kinds.most_common(5))}")
        for p in found[:5]:
            print("   ", p)
        bad += bool(found)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
