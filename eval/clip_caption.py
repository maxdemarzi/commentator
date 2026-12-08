"""Clip-level evaluation on pirata's v2 split, ported from pirata's
scripts/eval-match-caption.py. The numbers are identical for the same inputs.

Rules built in:
  * One prediction per clip, scored against the human label. No candidate
    selection, routing, fusion or text edits that read the references.
  * Default split is val. Test is refused unless --final is passed, and every
    test run is appended to eval/TEST_RUNS.log (tracked in git) so peeking shows.
  * Video-level bootstrap 95% CIs, since clips from one video are correlated.
  * Constant baselines are reported beside every model, via --baselines.

Gold fields come from data/pirata (see ingest.export_from_pirata):
  tags              <- tags_sft (pirata's normalised tags)
  starting_position <- starting_position_heuristic (inferred from note text; noisy)
  note              <- note_role_normalized
  footage_type, outcome, credit as stored.

Predictions: JSONL, one object per clip:
  {clip_id, tags[], starting_position, outcome, credit, footage_type, note}

Usage:
  uv run python -m eval.clip_caption --baselines
  uv run python -m eval.clip_caption --pred preds.jsonl [--only-predicted] [--json out.json]
  uv run python -m eval.clip_caption --pred preds.jsonl --split test --final
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

from ingest.pirata_data import DEFAULT_DIR, load_clips

FIELDS = ["footage_type", "starting_position", "outcome", "credit"]
BOOTSTRAPS = 300
TEST_RUNS_LOG = Path(__file__).resolve().parent / "TEST_RUNS.log"


# ------------------------------------------------------------------- gold data


def load_gold(split: str, *, data_dir: Path = DEFAULT_DIR, final: bool = False) -> list[dict]:
    """Gold clips for one split, in pirata's SFT order (baselines depend on it)."""
    df = load_clips(split, data_dir=data_dir, allow_sealed_test=final and split == "test")
    if df["sft_index"].isna().any():
        raise SystemExit(f"{int(df['sft_index'].isna().sum())} {split} clips lack pirata SFT fields")
    df = df.sort_values("sft_index", kind="stable")
    return [
        {
            "clip_id": r.clip_id,
            "youtube_id": r.youtube_id,
            "tags": list(r.tags_sft),
            "starting_position": r.starting_position_heuristic,
            "footage_type": r.footage_type,
            "outcome": r.outcome,
            "credit": r.credit,
            "note_role_normalized": r.note_role_normalized,
        }
        for r in df.itertuples(index=False)
    ]


def load_predictions(path: Path) -> dict[str, dict]:
    pred: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            p = json.loads(line)
            if "clip_id" not in p:
                raise SystemExit(f"{path}:{n}: prediction has no clip_id")
            if p["clip_id"] in pred:
                raise SystemExit(f"{path}:{n}: second prediction for clip {p['clip_id']} (one per clip)")
            pred[p["clip_id"]] = p
    return pred


# --------------------------------------------------------------------- metrics


def toks(s: str | None) -> list[str]:
    return re.findall(r"[a-z0-9']+", (s or "").lower())


def lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str | None, ref: str | None) -> float:
    p, r = toks(pred), toks(ref)
    n = lcs(p, r)
    if not n:
        return 0.0
    prec, rec = n / len(p), n / len(r)
    return 2 * prec * rec / (prec + rec)


def score(gold: list[dict], pred: dict[str, dict]) -> list[dict]:
    """Per-clip scores. A missing prediction counts as empty."""
    rows = []
    for g in gold:
        p = pred.get(g["clip_id"], {})
        gt, pt = set(g["tags"]), set(p.get("tags") or [])
        row = {
            "vid": g["youtube_id"],
            "tp": len(gt & pt),
            "fp": len(pt - gt),
            "fn": len(gt - pt),
            "rouge": rouge_l(p.get("note"), g["note_role_normalized"]),
        }
        for f in FIELDS:
            row[f] = float(p.get(f) == g[f])
        rows.append(row)
    return rows


def aggregate(rows: list[dict]) -> dict[str, float]:
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {
        "tag_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "tag_precision": prec,
        "tag_recall": rec,
        "note_rouge_l": sum(r["rouge"] for r in rows) / len(rows),
    }
    for f in FIELDS:
        out[f] = sum(r[f] for r in rows) / len(rows)
    return out


def evaluate(gold: list[dict], pred: dict[str, dict], boots: int = BOOTSTRAPS, seed: int = 0) -> dict:
    """Point estimates plus video-level bootstrap 95% CIs."""
    rows = score(gold, pred)
    point = aggregate(rows)
    by_video: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_video[r["vid"]].append(r)
    videos = list(by_video)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = collections.defaultdict(list)
    for _ in range(boots):
        sample = [r for v in (rng.choice(videos) for _ in videos) for r in by_video[v]]
        for k, v in aggregate(sample).items():
            samples[k].append(v)
    metrics = {}
    for k, v in point.items():
        s = sorted(samples[k])
        metrics[k] = {"value": v, "ci95": [s[int(0.025 * boots)], s[int(0.975 * boots)]]}
    return {"clips": len(gold), "videos": len(videos), "metrics": metrics}


def print_report(name: str, result: dict) -> None:
    print(f"\n== {name}  ({result['clips']} clips, {result['videos']} videos)")
    for k, m in result["metrics"].items():
        lo, hi = m["ci95"]
        print(f"  {k:18} {m['value']:7.4f}   95% CI [{lo:.4f}, {hi:.4f}]")


# ------------------------------------------------------------------- baselines


def baseline_predictions(train: list[dict], target: list[dict]) -> dict[str, dict[str, dict]]:
    """Trivial floors a model has to beat, built from train only."""
    majority = {f: collections.Counter(c[f] for c in train).most_common(1)[0][0] for f in FIELDS}
    tag_counts = collections.Counter(t for c in train for t in c["tags"])
    # Best single constant note: of 150 random train notes, the one with the
    # highest mean ROUGE-L against 300 other random train notes.
    rng = random.Random(0)
    candidates, refs = rng.sample(train, 150), rng.sample(train, 300)
    best = max(
        candidates,
        key=lambda c: sum(rouge_l(c["note_role_normalized"], r["note_role_normalized"]) for r in refs),
    )
    const = {**majority, "tags": [tag_counts.most_common(1)[0][0]], "note": best["note_role_normalized"]}

    # Tag-prior sampling: 2 tags per clip drawn from train tag frequencies.
    srng = random.Random(1)
    tags, weights = zip(*tag_counts.items())
    sampled = {c["clip_id"]: {**const, "tags": list(set(srng.choices(tags, weights, k=2)))} for c in target}

    return {
        "BASELINE constant (train-majority fields, top-1 tag, best constant note)": {
            c["clip_id"]: const for c in target
        },
        "BASELINE tag-prior sampling (2 tags/clip from train marginals)": sampled,
    }


# ------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clip-level caption evaluation on pirata's v2 split.")
    ap.add_argument("--pred", type=Path, help="predictions JSONL")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required to score the sealed test split")
    ap.add_argument("--baselines", action="store_true", help="report constant baselines on val")
    ap.add_argument(
        "--only-predicted",
        action="store_true",
        help="score only clips that have a prediction (e.g. clips without frames); baselines use the same clips",
    )
    ap.add_argument("--json", type=Path, help="also write all results to this JSON file")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    a = ap.parse_args(argv)

    if not (a.pred or a.baselines):
        ap.error("nothing to do: pass --pred and/or --baselines")
    if a.split == "test" and not a.final:
        ap.error("refusing: test is sealed. Pass --final only for the one end-of-project run.")
    if a.baselines and a.split == "test":
        ap.error("baselines are reported on val only")

    pred = load_predictions(a.pred) if a.pred else None
    keep = set(pred) if pred is not None and a.only_predicted else None
    results: dict[str, dict] = {}

    if a.baselines:
        train = load_gold("train", data_dir=a.data_dir)
        val = [c for c in load_gold("val", data_dir=a.data_dir) if keep is None or c["clip_id"] in keep]
        for name, bpred in baseline_predictions(train, val).items():
            results[name] = evaluate(val, bpred)
            print_report(name, results[name])

    if pred is not None:
        gold = load_gold(a.split, data_dir=a.data_dir, final=a.final)
        gold_ids = {g["clip_id"] for g in gold}
        if extra := set(pred) - gold_ids:
            print(f"ERROR: {len(extra)} predictions are for clips outside the {a.split} split", file=sys.stderr)
            return 1
        if keep is not None:
            gold = [g for g in gold if g["clip_id"] in keep]
        elif missing := len(gold_ids - set(pred)):
            print(f"note: {missing} {a.split} clips have no prediction and score as empty "
                  "(use --only-predicted to skip them)")
        name = str(a.pred)
        results[name] = evaluate(gold, pred)
        print_report(name, results[name])
        if a.split == "test":
            with TEST_RUNS_LOG.open("a", encoding="utf-8") as fh:
                fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {a.pred}\n")
            print(f"\nlogged to {TEST_RUNS_LOG}")

    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"split": a.split, "only_predicted": a.only_predicted, "results": results}
        a.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
