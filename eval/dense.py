"""Dense (whole-match) metrics on timeline.v1 files (Phase 0.4).

Gold and predicted timelines are matched by file name ({youtube_id}.json).

Positions are compared on a grid (default 2 Hz) over the time the gold
timeline labels, skipping gold "unknown":
  position_acc    share of grid points with the right core position
  position_f1     macro-F1 over the core positions present in gold
  holder_acc      among points with the right position and a gold holder,
                  share with the right holder
  edit_score      segmental edit score (Lea et al. 2016): 100 * (1 -
                  Levenshtein / longer length) over the runs of
                  (position, holder) on the grid; penalises fragmentation
Events, matched one-to-one by type and actor within +/- TOL s:
  event_precision, event_recall, event_f1
Score (only for matches whose gold timeline has a ruleset that scores points):
  score_exact     predicted final score equals gold (scoring engine on both)
  winner_acc      predicted winner and method equal gold

Every metric is pooled over matches and reported with a match-level bootstrap
CI (300 resamples, seed 0), beside a constant baseline from train: a whole
match of "standing" with no holder and no events.

    uv run python -m eval.dense --gold data/dense/gold --pred <dir> [--baseline]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from timeline import check, score_timeline
from timeline.validate import resolve_ruleset

GRID_HZ = 2.0
TOL = 2.0
BOOTS = 300
CONSTANT_POSITION = "standing"  # most common starting_position in pirata train


# ---------------------------------------------------------------- positions

def label_at(positions: list[dict], t: float) -> tuple[str, str | None] | None:
    for p in positions:
        if p["start"] <= t < p["end"]:
            return p["position"], p["holder"]
    return None


def grid(gold: dict, hz: float = GRID_HZ) -> list[float]:
    pts = []
    for p in gold["positions"]:
        if p["position"] == "unknown":
            continue
        t = p["start"]
        while t < p["end"]:
            pts.append(round(t, 6))
            t += 1 / hz
    return sorted(set(pts))


def runs(seq: list) -> list:
    out = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def levenshtein(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def position_counts(gold: dict, pred: dict, hz: float = GRID_HZ) -> dict:
    """Sufficient statistics for one match, so metrics can be pooled and bootstrapped."""
    pts = grid(gold, hz)
    g_seq, p_seq = [], []
    c = Counter()
    per_class = Counter()  # (label, "tp"/"fp"/"fn")
    for t in pts:
        gl = label_at(gold["positions"], t)
        pl = label_at(pred["positions"], t) or ("unknown", None)
        g_seq.append(gl)
        p_seq.append(pl)
        c["n"] += 1
        if gl[0] == pl[0]:
            c["pos_ok"] += 1
            per_class[(gl[0], "tp")] += 1
            if gl[1] is not None:
                c["holder_n"] += 1
                c["holder_ok"] += gl[1] == pl[1]
        else:
            per_class[(gl[0], "fn")] += 1
            per_class[(pl[0], "fp")] += 1
    gr, pr = runs(g_seq), runs(p_seq)
    c["edit_dist"] = levenshtein(gr, pr)
    c["edit_norm"] = max(len(gr), len(pr))
    return {"c": c, "per_class": per_class, "gold_classes": {g[0] for g in g_seq}}


# ------------------------------------------------------------------- events

def event_counts(gold: dict, pred: dict, tol: float = TOL) -> Counter:
    used = set()
    tp = 0
    for g in gold["events"]:
        best = None
        for j, p in enumerate(pred["events"]):
            if j in used or p["type"] != g["type"] or p["actor"] != g["actor"]:
                continue
            d = abs(p["t"] - g["t"])
            if d <= tol and (best is None or d < best[0]):
                best = (d, j)
        if best:
            used.add(best[1])
            tp += 1
    return Counter(tp=tp, gold=len(gold["events"]), pred=len(pred["events"]))


# -------------------------------------------------------------------- score

def score_counts(gold: dict, pred: dict) -> Counter:
    rules = resolve_ruleset(gold)
    if rules is None or not rules.scores_points:
        return Counter()
    g = score_timeline(gold, rules)
    p = score_timeline({**pred, "match": {**pred["match"], "ruleset": rules.name}}, rules)
    return Counter(n=1, exact=g["score"] == p["score"],
                   winner=(g["result"]["winner"], g["result"]["method"]) ==
                          (p["result"]["winner"], p["result"]["method"]))


# ---------------------------------------------------------------- aggregate

def match_stats(gold: dict, pred: dict, hz: float = GRID_HZ, tol: float = TOL) -> dict:
    return {"pos": position_counts(gold, pred, hz), "ev": event_counts(gold, pred, tol),
            "sc": score_counts(gold, pred)}


def _ratio(a, b):
    return a / b if b else None


def aggregate(stats: list[dict]) -> dict[str, float | None]:
    c, per, classes, ev, sc = Counter(), Counter(), set(), Counter(), Counter()
    for s in stats:
        c.update(s["pos"]["c"])
        per.update(s["pos"]["per_class"])
        classes |= s["pos"]["gold_classes"]
        ev.update(s["ev"])
        sc.update(s["sc"])
    f1s = []
    for k in classes:
        tp, fp, fn = per[(k, "tp")], per[(k, "fp")], per[(k, "fn")]
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    prec, rec = _ratio(ev["tp"], ev["pred"]), _ratio(ev["tp"], ev["gold"])
    return {
        "position_acc": _ratio(c["pos_ok"], c["n"]),
        "position_f1": sum(f1s) / len(f1s) if f1s else None,
        "holder_acc": _ratio(c["holder_ok"], c["holder_n"]),
        "edit_score": 100 * (1 - c["edit_dist"] / c["edit_norm"]) if c["edit_norm"] else None,
        "event_precision": prec,
        "event_recall": rec,
        "event_f1": (2 * prec * rec / (prec + rec) if prec and rec else 0.0) if ev["gold"] else None,
        "score_exact": _ratio(sc["exact"], sc["n"]),
        "winner_acc": _ratio(sc["winner"], sc["n"]),
    }


def evaluate(pairs: dict[str, tuple[dict, dict]], boots: int = BOOTS, seed: int = 0,
             hz: float = GRID_HZ, tol: float = TOL) -> dict:
    keys = sorted(pairs)
    stats = {k: match_stats(*pairs[k], hz=hz, tol=tol) for k in keys}
    value = aggregate(list(stats.values()))
    rng = random.Random(seed)
    samples = [aggregate([stats[rng.choice(keys)] for _ in keys]) for _ in range(boots)]
    ci = {}
    for m in value:
        xs = sorted(s[m] for s in samples if s[m] is not None)
        ci[m] = (xs[int(0.025 * len(xs))], xs[min(int(0.975 * len(xs)), len(xs) - 1)]) if xs else None
    return {"matches": len(keys), "metrics": {m: {"value": value[m], "ci95": ci[m]} for m in value}}


def constant_prediction(gold: dict) -> dict:
    end = max([p["end"] for p in gold["positions"]] + [e["t"] for e in gold["events"]] + [0.0])
    return {"schema_version": "timeline.v1", "match": gold["match"],
            "positions": [{"start": 0.0, "end": end + 1, "position": CONSTANT_POSITION, "holder": None}],
            "events": []}


def load_dir(path: Path) -> dict[str, dict]:
    return {p.stem: check(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(path.glob("*.json"))}


def report(name: str, result: dict) -> None:
    print(f"\n== {name}  ({result['matches']} matches)")
    for m, r in result["metrics"].items():
        if r["value"] is None:
            print(f"  {m:18s}   n/a")
        else:
            lo, hi = r["ci95"]
            print(f"  {m:18s} {r['value']:7.4f}   95% CI [{lo:.4f}, {hi:.4f}]")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--pred", type=Path)
    ap.add_argument("--baseline", action="store_true", help="also report the constant baseline")
    ap.add_argument("--hz", type=float, default=GRID_HZ)
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    gold = load_dir(args.gold)
    if not gold:
        raise SystemExit(f"no gold timelines in {args.gold}")
    results = {}
    if args.baseline:
        results["constant baseline (standing, no events)"] = evaluate(
            {k: (g, constant_prediction(g)) for k, g in gold.items()}, hz=args.hz, tol=args.tol)
    if args.pred:
        pred = load_dir(args.pred)
        missing = sorted(set(gold) - set(pred))
        if missing:
            raise SystemExit(f"predictions missing for {len(missing)} matches, e.g. {missing[0]}")
        results[str(args.pred)] = evaluate({k: (gold[k], pred[k]) for k in gold}, hz=args.hz, tol=args.tol)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for name, r in results.items():
            report(name, r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
