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
# All 16 frames per clip (pirata's 8 are a byte-identical subset), from ../bjj-coach.
DENSE16_DIR = REPO.parent / "bjj-coach" / "data" / "video_sft" / "frames_500"
FRAME_SETS = {8: (FRAME_DIR, FRAME_INDICES), 16: (DENSE16_DIR, tuple(range(16)))}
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


def outcome_defs_v2(train: list[dict]) -> str:
    """Outcome/credit instructions that state how the gold labels were made.

    Pirata's labels come from an LLM reading the commentator's note, not from
    the frames. v1 left two of its conventions implicit, and on val Claude
    answered a different question (STALLED/NEITHER far above their rates).
    Base rates and the outcome->credit pairing are computed from train only.
    """
    n = len(train)
    out = collections.Counter(c["outcome"] for c in train)
    pair = collections.Counter((c["outcome"], c["credit"]) for c in train)
    rates = ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in out.most_common())

    def usual(o):
        cred, k = max(((c, pair[(o, c)]) for c in ("ATTACKER", "COUNTER", "NEITHER")), key=lambda x: x[1])
        return f"{o} -> {cred} ({100 * k / out[o]:.0f}%)"

    pairs = "; ".join(usual(o) for o, _ in out.most_common())
    return f"""How these two labels were made: a commentator cut each clip around ONE notable technique
(the focus technique, usually the first tag) and wrote a note on it. The labels record what
that note says the technique achieved, judged from the point of view of the player who
attempted it ("the attacker"). Label the same thing: the result of the focus technique.

The result often lands at or just after the last frame, or is only partly visible. Then
give the most likely result of the attempt, given that the clip was chosen because
something happened. Do not label an exchange STALLED or UNCLEAR just because it has not
visibly finished by frame 8.

outcome is exactly one of:
  SUBMITTED  the submission was completed: the opponent tapped or the match ended by submission
  ADVANCED   no submission, but the attacker got a better position, a takedown, a sweep,
             a pass, a back take, or scored (including "finishing" a takedown or pass)
  DEFENDED   the opponent stopped, escaped or slipped it; the attacker gained nothing
  REVERSED   it was stopped AND the opponent ended up better off
  STALLED    genuinely nothing changed for either player (rare)
  UNCLEAR    you truly cannot guess how it went (rare)

credit is who came out ahead in that exchange:
  ATTACKER   the attacker (any successful attempt)
  COUNTER    the opponent, including by successfully defending or escaping it
  NEITHER    no one (only for STALLED or UNCLEAR)

In the labelled data, credit almost always follows outcome: {pairs}.
How often each outcome occurs: {rates}.

Wrestling clips are never SUBMITTED. What matters is who is ahead when the exchange
ends, not what happened halfway through."""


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


def clip_frames(clip: dict, n_frames: int = 8) -> list[tuple[str, bytes]]:
    """(caption, webp bytes) for the clip's frames, in order. Frame i of 16 sits at i/15 of the clip."""
    frame_dir, indices = FRAME_SETS[n_frames]
    dur = max(clip["end_seconds"] - clip["start_seconds"], 1)
    return [
        (f"Frame {n} of {n_frames} (t = {i / 15 * dur:.1f} s)",
         (frame_dir / clip["clip_id"] / f"frame_{i:02d}.webp").read_bytes())
        for n, i in enumerate(indices, 1)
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


def build_system_prompt(vocab: dict, train: list[dict], n_examples: int = 10, seed: int = 0,
                        outcome_prompt: str = "v1", n_frames: int = 8) -> str:
    outcome_defs = OUTCOME_DEFS if outcome_prompt == "v1" else outcome_defs_v2(train)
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

    return f"""You are an expert grappling analyst (BJJ, no-gi submission grappling and wrestling). You label short clips of match and training footage. Each clip is one exchange, usually 5 to 20 seconds long. You see {n_frames} frames sampled in order from the start to the end of the clip, each with its time offset.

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

{outcome_defs}

note: one to three sentences of technical play-by-play, about 200 characters, in the present tense.
Refer to the athletes as "the attacker" and "the defender", not by name or appearance. Name the
starting position, the technique and how it ends, using standard grappling vocabulary.

Examples of correct labels (from other clips):
{ex_lines}"""


OUTCOME_PROMPTS = ("v1", "v2")


def build_task(outcome_prompt: str = "v1", n_frames: int = 8) -> tuple[dict, str, dict]:
    """(vocab, system prompt, JSON schema), all from train."""
    if outcome_prompt not in OUTCOME_PROMPTS:
        raise ValueError(f"outcome_prompt must be one of {OUTCOME_PROMPTS}")
    train = load_gold("train")
    vocab = build_vocab(train)
    return vocab, build_system_prompt(vocab, train, outcome_prompt=outcome_prompt, n_frames=n_frames), build_schema(vocab)


def select_clips(limit: int | None, tar_path: Path = DEFAULT_TAR, n_frames: int = 8) -> tuple[list[dict], int]:
    """Val clips that have frames (first `limit` if given), plus the val total.

    The clip set is always the one with pirata's 8 frames, so runs with more
    frames cover the same clips; a clip missing its denser frames is an error.
    """
    val = load_val_clips()
    have = ensure_frames({c["clip_id"] for c in val}, tar_path)
    clips = [c for c in val if c["clip_id"] in have]
    clips = clips[:limit] if limit else clips
    frame_dir, indices = FRAME_SETS[n_frames]
    lacking = [c["clip_id"] for c in clips
               if not all((frame_dir / c["clip_id"] / f"frame_{i:02d}.webp").is_file() for i in indices)]
    if lacking:
        raise SystemExit(f"{len(lacking)} clips lack {n_frames} frames in {frame_dir}, e.g. {lacking[0]}")
    return clips, len(val)


def done_ids(preds_path: Path) -> set[str]:
    if not preds_path.exists():
        return set()
    with preds_path.open(encoding="utf-8") as fh:
        return {json.loads(line)["clip_id"] for line in fh if line.strip()}
