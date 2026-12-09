"""Pirata anchors for the dense dev matches: the starting point for labelling.

For each dev match in eval/dense_set.json, writes data/dense/anchors/{id}.json:
pirata's clips in time order, each with its note, tags, outcome and credit,
the core position its starting_position maps to, and the timeline event types
its tags suggest (with the tag as `detail`). These are hints for the labeller
(and later for the LLM proposal step), not labels: starting_position is
pirata's text heuristic, and clip windows are cut around highlights.

Dev (val) matches only. Test anchors are never written.

    uv run python -m eval.dense_anchors
"""

from __future__ import annotations

import json
from pathlib import Path

from ingest.pirata_data import load_clips, load_tags
from timeline.positions import ACTION_TO_EVENT, CATEGORY_TO_EVENT, FINE_TO_CORE

REPO = Path(__file__).resolve().parent.parent
SET = REPO / "eval" / "dense_set.json"
OUT = REPO / "data" / "dense" / "anchors"


def suggested_events(tags: list[str], category: dict[str, str]) -> list[dict]:
    out = []
    for t in tags:
        kind = ACTION_TO_EVENT.get(t) or CATEGORY_TO_EVENT.get(category.get(t, ""))
        if kind:
            out.append({"type": kind, "detail": t})
    return out


def anchors_for(clips, category: dict[str, str]) -> list[dict]:
    rows = []
    for c in clips.sort_values("start_seconds").itertuples(index=False):
        tags = list(c.tags_sft) if c.tags_sft is not None else []
        rows.append({
            "clip_id": c.clip_id, "start": int(c.start_seconds), "end": int(c.end_seconds),
            "note": c.note, "tags": tags,
            "starting_position": c.starting_position_heuristic,
            "core_position": FINE_TO_CORE.get(c.starting_position_heuristic),
            "outcome": c.outcome, "credit": c.credit,
            "suggested_events": suggested_events(tags, category),
            "source": "pirata:note",
        })
    return rows


def main() -> int:
    dev = json.loads(SET.read_text(encoding="utf-8"))["dev"]
    val = load_clips(("val",))
    tags = load_tags()
    category = dict(zip(tags.slug, tags.category))
    OUT.mkdir(parents=True, exist_ok=True)
    for m in dev:
        rows = anchors_for(val[val.youtube_id == m["youtube_id"]], category)
        doc = {"youtube_id": m["youtube_id"], "event": m["event"], "ruleset": m["ruleset"],
               "athletes": m["athletes"], "anchors": rows}
        (OUT / f"{m['youtube_id']}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
        n_ev = sum(len(r["suggested_events"]) for r in rows)
        print(f"{m['youtube_id']}: {len(rows)} anchors, {n_ev} suggested events")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
