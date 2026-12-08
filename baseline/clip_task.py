"""The clip-labelling task shared by every baseline backend (Claude, local
Ollama, vLLM on RunPod): val clips, frames, label vocabularies, JSON schema
and prompt. Built from the train split only, so backends are compared on
exactly the same task.
"""

from __future__ import annotations

import collections
import json
import random
import sys
import tarfile
from pathlib import Path

from eval.clip_caption import load_gold
from ingest.pirata_data import load_clips, load_knowledge_graph

REPO = Path(__file__).resolve().parents[1]
DEFAULT_TAR = REPO.parent / "pirata" / "tmp" / "match_frames_trainval.tar"
FRAME_DIR = REPO / "data" / "frames"
# Of 16 evenly spaced frames per clip, pirata packed these 8.
FRAME_INDICES = (0, 1, 4, 7, 10, 13, 14, 15)
FRAME_SIZE = (640, 360)

OUTCOME_DEFS = """\
Judge what happens to the clip's main (focus) technique, from the point of view of
the player who attempts it. That player is "the attacker"; the other is "the defender".

outcome is exactly one of:
  SUBMITTED  a submission was completed: the opponent tapped, or the match was won by submission
  ADVANCED   no submission, but the attacker got a better position, a takedown, a sweep,
             a pass, a back take, or scored
  DEFENDED   it was stopped, escaped or slipped; the attacker gained nothing
  REVERSED   it was stopped AND the defender ended up better off
  STALLED    nothing changed for either player
  UNCLEAR    you cannot tell how it ended

credit is exactly one of:
  ATTACKER   the attacker came out ahead
  COUNTER    the defender came out ahead
  NEITHER    no one came out ahead

"Finishing" a takedown, pass or back take is ADVANCED, not SUBMITTED. Wrestling
clips are never SUBMITTED. What matters is who is ahead when the clip stops, not
what happened halfway through."""


# ------------------------------------------------------------------ clips


def load_val_clips() -> list[dict]:
    """Val gold clips in pirata's SFT order, with clip window and title metadata."""
    meta = {r.clip_id: r for r in load_clips("val").itertuples(index=False)}

    def text(v):
        return v if isinstance(v, str) else None

    out = []
    for g in load_gold("val"):
        m = meta[g["clip_id"]]
        out.append({**g, "start_seconds": int(m.start_seconds), "end_seconds": int(m.end_seconds),
                    "athlete1": text(m.athlete1), "athlete2": text(m.athlete2), "event": text(m.event)})
    return out


# ----------------------------------------------------------------- frames


def ensure_frames(clip_ids: set[str], tar_path: Path = DEFAULT_TAR, frame_dir: Path = FRAME_DIR) -> set[str]:
    """Extract the clips' frames from pirata's tar once. Returns clips with all 8 frames."""
    def complete(cid: str) -> bool:
        d = frame_dir / cid
        return all((d / f"frame_{i:02d}.webp").is_file() for i in FRAME_INDICES)

    # Clips known to be absent from the tar, so later runs skip the 2 GB scan.
    missing_file = frame_dir / "_missing_from_tar.json"
    known_missing = set(json.loads(missing_file.read_text(encoding="utf-8"))) if missing_file.exists() else set()
    todo = {c for c in clip_ids if not complete(c)} - known_missing
    if todo:
        print(f"extracting frames for {len(todo)} clips from {tar_path} ...", file=sys.stderr)
        with tarfile.open(tar_path) as tf:
            for m in tf:
                parts = m.name.split("/")
                if not m.isfile() or len(parts) != 3 or parts[1] not in todo:
                    continue
                out = frame_dir / parts[1] / parts[2]
                out.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as src:  # write bytes ourselves; never trust tar paths
                    out.write_bytes(src.read())
        frame_dir.mkdir(parents=True, exist_ok=True)
        absent = known_missing | {c for c in todo if not complete(c)}
        missing_file.write_text(json.dumps(sorted(absent)), encoding="utf-8")
    return {c for c in clip_ids if complete(c)}


def clip_frames(clip: dict, frame_dir: Path = FRAME_DIR) -> list[tuple[str, bytes]]:
    """(caption, webp bytes) for the clip's 8 frames, in order."""
    dur = max(clip["end_seconds"] - clip["start_seconds"], 1)
    return [
        (f"Frame {n} of 8 (t = {i / 15 * dur:.1f} s)", (frame_dir / clip["clip_id"] / f"frame_{i:02d}.webp").read_bytes())
        for n, i in enumerate(FRAME_INDICES, 1)
    ]


def clip_request_text(clip: dict, conditioned: bool) -> str:
    lines = [f"Clip length: {clip['end_seconds'] - clip['start_seconds']} s."]
    if conditioned:
        names = " vs ".join(n for n in (clip.get("athlete1"), clip.get("athlete2")) if n)
        if names:
            lines.append(f"Athletes (from the video title): {names}.")
        if clip.get("event"):
            lines.append(f"Event: {clip['event']}.")
    lines.append("Label this clip.")
    return "\n".join(lines)


# ----------------------------------------------------------------- prompt


def build_vocab(train: list[dict]) -> dict:
    """Label vocabularies, from train only."""
    vocab = {f: sorted({c[f] for c in train if c[f]}) for f in ("footage_type", "starting_position", "outcome", "credit")}
    tag_counts = collections.Counter(t for c in train for t in c["tags"])
    vocab["tags"] = sorted(tag_counts)
    vocab["tag_counts"] = tag_counts
    vocab["mean_tags"] = sum(len(c["tags"]) for c in train) / len(train)
    return vocab


def build_schema(vocab: dict) -> dict:
    return {
        "type": "object",
        "properties": {
            "footage_type": {"type": "string", "enum": vocab["footage_type"]},
            "starting_position": {"type": "string", "enum": vocab["starting_position"]},
            "tags": {"type": "array", "items": {"type": "string", "enum": vocab["tags"]}},
            "outcome": {"type": "string", "enum": vocab["outcome"]},
            "credit": {"type": "string", "enum": vocab["credit"]},
            "note": {"type": "string"},
        },
        "required": ["footage_type", "starting_position", "tags", "outcome", "credit", "note"],
        "additionalProperties": False,
    }


def build_system_prompt(vocab: dict, train: list[dict], n_examples: int = 10, seed: int = 0) -> str:
    kg = load_knowledge_graph()
    synonyms = {t["slug"]: t.get("synonyms", []) for t in kg["tags"]}
    category = {t["slug"]: t.get("category", "") for t in kg["tags"]}

    by_cat: dict[str, list[str]] = collections.defaultdict(list)
    for slug in vocab["tags"]:
        syn = [s for s in synonyms.get(slug, []) if s.lower().replace(" ", "-") != slug][:4]
        by_cat[category.get(slug) or "other"].append(f"{slug}" + (f" ({', '.join(syn)})" if syn else ""))
    tag_lines = "\n".join(f"  {cat}: " + "; ".join(items) for cat, items in sorted(by_cat.items()))

    rng = random.Random(seed)
    examples = rng.sample([c for c in train if c["tags"] and c["note_role_normalized"]], n_examples)
    ex_lines = "\n".join(
        json.dumps({
            "footage_type": c["footage_type"], "starting_position": c["starting_position"], "tags": c["tags"],
            "outcome": c["outcome"], "credit": c["credit"], "note": c["note_role_normalized"],
        }, ensure_ascii=False)
        for c in examples
    )
    top_tags = ", ".join(t for t, _ in vocab["tag_counts"].most_common(15))

    return f"""You are an expert grappling analyst (BJJ, no-gi submission grappling and wrestling). You label short clips of match and training footage. Each clip is one exchange, usually 5 to 20 seconds long. You see 8 frames sampled in order from the start to the end of the clip, each with its time offset.

The footage is mostly broadcast video: expect overlays, scoreboards, close-ups, referees, crowds and camera cuts. Focus on the two athletes. Label what the frames show; if something is uncertain, give your best single guess rather than hedging.

Return one JSON object with these fields.

footage_type: one of {", ".join(vocab["footage_type"])}.
  nogi-competition = no-gi grappling match; gi = gi match; wrestling = freestyle, folkstyle or Greco
  wrestling; training = training rolls, drilling or vlogs; other = anything else.

starting_position: the position at the start of the clip, one of:
  {", ".join(vocab["starting_position"])}

tags: the canonical techniques and positions that the exchange is about, from this vocabulary only
(synonyms in brackets). Clips average {vocab["mean_tags"]:.1f} tags; most have 1 or 2. Tag the focus
technique and any position or technique that is central to it. Do not list everything visible.
{tag_lines}
  Most common tags: {top_tags}

{OUTCOME_DEFS}

note: one to three sentences of technical play-by-play, about 200 characters, in the present tense.
Refer to the athletes as "the attacker" and "the defender", not by name or appearance. Name the
starting position, the technique and how it ends, using standard grappling vocabulary.

Examples of correct labels (from other clips):
{ex_lines}"""


def build_task() -> tuple[dict, str, dict]:
    """(vocab, system prompt, JSON schema), all from train."""
    train = load_gold("train")
    vocab = build_vocab(train)
    return vocab, build_system_prompt(vocab, train), build_schema(vocab)


def select_clips(limit: int | None, tar_path: Path = DEFAULT_TAR) -> tuple[list[dict], int]:
    """Val clips that have frames (first `limit` if given), plus the val total."""
    val = load_val_clips()
    have = ensure_frames({c["clip_id"] for c in val}, tar_path)
    clips = [c for c in val if c["clip_id"] in have]
    return (clips[:limit] if limit else clips), len(val)


def done_ids(preds_path: Path) -> set[str]:
    if not preds_path.exists():
        return set()
    with preds_path.open(encoding="utf-8") as fh:
        return {json.loads(line)["clip_id"] for line in fh if line.strip()}
