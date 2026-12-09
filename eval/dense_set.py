"""Choose the dense-evaluation matches (Phase 0.4), deterministically, from metadata only.

A pirata "video" is often a whole event stream (hours, dozens of matches);
the unit we label is one match. Rules, applied per split:

1. Candidates are videos that look like one match: athlete names in the title
   metadata, at least MIN_CLIPS pirata clips (anchors for the labeller), and
   pirata clips spanning at most MAX_SPAN_MIN minutes.
2. BJJ matches (footage nogi-competition or gi) and wrestling matches are
   picked separately; wrestling is kept to one per split because the scoring
   rulesets don't cover it.
3. Diversity: round-robin over rulesets (adcc, sub_only, ibjjf, unknown),
   at most one video per pirata source group, most clips first, ties by id.

Test matches are chosen once, by the same rules, before any model work, and
written to the sealed folder. Only their hash is tracked (eval/dense_set.json),
in the same spirit as TEST_LOCK.json. Nothing is read from test beyond
title metadata and clip counts.

    uv run python -m eval.dense_set           # writes eval/dense_set.json + sealed test list
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ingest.pirata_data import load_clips
from scoring import ruleset_for_event

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "eval" / "dense_set.json"
SEALED = REPO / "data" / "pirata" / "sealed" / "dense_test.json"
MIN_CLIPS = 5
MAX_SPAN_MIN = 30
BJJ_FOOTAGE = {"nogi-competition", "gi"}
RULESET_ORDER = ("adcc", "sub_only", "ibjjf", None)


def candidates(clips: pd.DataFrame) -> pd.DataFrame:
    def first(s):
        s = s.dropna()
        return s.iat[0] if len(s) else None

    g = clips.groupby("youtube_id").agg(
        n_clips=("clip_id", "size"), first_s=("start_seconds", "min"), last_s=("end_seconds", "max"),
        footage=("footage_type", lambda s: s.mode().iat[0]), event=("event", first),
        athlete1=("athlete1", first), athlete2=("athlete2", first), group=("group", "first"),
    ).reset_index()
    g["span_min"] = (g.last_s - g.first_s) / 60
    g["ruleset"] = [(r.name if (r := ruleset_for_event(e)) else None) for e in g.event]
    ok = g.athlete1.notna() & (g.n_clips >= MIN_CLIPS) & (g.span_min <= MAX_SPAN_MIN)
    return g[ok]


def pick(c: pd.DataFrame, n: int) -> list[dict]:
    c = c.sort_values(["n_clips", "youtube_id"], ascending=[False, True])
    def ruleset(row):  # pandas turns None into NaN
        return row.ruleset if isinstance(row.ruleset, str) else None

    queues = {r: [row for _, row in c.iterrows() if ruleset(row) == r] for r in RULESET_ORDER}
    picked, groups = [], set()
    while len(picked) < n and any(queues.values()):
        for r in RULESET_ORDER:
            while queues[r]:
                row = queues[r].pop(0)
                if row.group not in groups:
                    picked.append(row)
                    groups.add(row.group)
                    break
            if len(picked) == n:
                break
    return [{"youtube_id": r.youtube_id, "event": r.event, "ruleset": ruleset(r), "footage": r.footage,
             "athletes": [r.athlete1, r.athlete2], "pirata_clips": int(r.n_clips),
             "clip_span_min": round(float(r.span_min), 1)} for r in picked]


def select(clips: pd.DataFrame, n_bjj: int, n_wrestling: int) -> list[dict]:
    c = candidates(clips)
    return pick(c[c.footage.isin(BJJ_FOOTAGE)], n_bjj) + pick(c[c.footage == "wrestling"], n_wrestling)


def digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev-bjj", type=int, default=9)
    ap.add_argument("--dev-wrestling", type=int, default=1)
    ap.add_argument("--test-bjj", type=int, default=4)
    ap.add_argument("--test-wrestling", type=int, default=1)
    args = ap.parse_args(argv)

    dev = select(load_clips(("val",)), args.dev_bjj, args.dev_wrestling)
    if SEALED.exists():  # the test choice is made once; never redraw it
        test_ids = json.loads(SEALED.read_text(encoding="utf-8"))["youtube_ids"]
    else:
        test = select(load_clips(("test",), allow_sealed_test=True), args.test_bjj, args.test_wrestling)
        test_ids = [m["youtube_id"] for m in test]
        SEALED.write_text(json.dumps({"youtube_ids": test_ids, "matches": test}, indent=2), encoding="utf-8")

    OUT.write_text(json.dumps({
        "rules": {"min_clips": MIN_CLIPS, "max_span_min": MAX_SPAN_MIN, "bjj_footage": sorted(BJJ_FOOTAGE),
                  "ruleset_order": [r or "unknown" for r in RULESET_ORDER]},
        "dev": dev,
        "test": {"count": len(test_ids), "sha256_sorted_ids": digest(test_ids),
                 "list": str(SEALED.relative_to(REPO)).replace("\\", "/")},
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for m in dev:
        print(f"{m['youtube_id']}  {m['ruleset'] or '-':8s} {m['footage']:16s} {m['pirata_clips']:3d} clips "
              f"{m['clip_span_min']:5.1f} min  {m['event']}")
    print(f"test: {len(test_ids)} matches sealed in {SEALED.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
