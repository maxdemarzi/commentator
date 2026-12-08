import json
from pathlib import Path

import pytest

from eval import clip_caption as cc
from ingest.pirata_data import DEFAULT_DIR

RUN1_PREDS = Path(__file__).resolve().parents[2] / "pirata" / "out" / "match_v2_run1" / "preds_val.jsonl"


def test_rouge_l():
    assert cc.rouge_l("a b c d", "a b c d") == 1.0
    assert cc.rouge_l("", "a b") == 0.0
    assert cc.rouge_l(None, "a b") == 0.0
    # LCS "a c" = 2; precision 2/3, recall 2/2
    assert cc.rouge_l("a x c", "a c") == pytest.approx(0.8)
    assert cc.toks("Knee-Cut, it's!") == ["knee", "cut", "it's"]


def gold_clip(cid, vid, tags, **kw):
    base = {"clip_id": cid, "youtube_id": vid, "tags": tags, "note_role_normalized": "the attacker passes",
            "footage_type": "nogi-competition", "starting_position": "half-guard", "outcome": "ADVANCED",
            "credit": "ATTACKER"}
    return {**base, **kw}


def test_score_and_aggregate():
    gold = [gold_clip("a", "v1", ["x", "y"]), gold_clip("b", "v2", ["z"])]
    pred = {"a": {"tags": ["x", "q"], "outcome": "ADVANCED", "note": "the attacker passes"}}  # b missing
    m = cc.evaluate(gold, pred, boots=20)["metrics"]
    # tp=1 fp=1 fn=2 -> precision .5, recall 1/3
    assert m["tag_precision"]["value"] == pytest.approx(0.5)
    assert m["tag_recall"]["value"] == pytest.approx(1 / 3)
    assert m["outcome"]["value"] == pytest.approx(0.5)
    assert m["credit"]["value"] == 0.0
    assert m["note_rouge_l"]["value"] == pytest.approx(0.5)
    lo, hi = m["outcome"]["ci95"]
    assert 0.0 <= lo <= hi <= 1.0


def test_duplicate_predictions_rejected(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps({"clip_id": "a"}) + "\n" + json.dumps({"clip_id": "a"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="second prediction"):
        cc.load_predictions(f)


def test_test_split_needs_final(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        cc.main(["--pred", str(f), "--split", "test"])


@pytest.mark.skipif(
    not (DEFAULT_DIR / "manifest.json").exists() or not RUN1_PREDS.exists(),
    reason="needs data/pirata export and pirata's Run 1 predictions",
)
def test_reproduces_pirata_run1():
    """Pinned to pirata's eval-match-caption.py output on the same inputs."""
    pred = cc.load_predictions(RUN1_PREDS)
    val = [g for g in cc.load_gold("val") if g["clip_id"] in pred]
    run1 = cc.evaluate(val, pred)
    assert (run1["clips"], run1["videos"]) == (841, 96)
    expected = {
        "tag_f1": (0.1900, 0.1602, 0.2420),
        "note_rouge_l": (0.2321, 0.2161, 0.2553),
        "footage_type": (0.8633, 0.6969, 0.9732),
        "starting_position": (0.3734, 0.3141, 0.4557),
        "outcome": (0.5077, 0.4406, 0.5989),
        "credit": (0.6207, 0.5538, 0.6974),
    }
    for k, (v, lo, hi) in expected.items():
        m = run1["metrics"][k]
        assert round(m["value"], 4) == v, k
        assert [round(x, 4) for x in m["ci95"]] == [lo, hi], k

    base = cc.baseline_predictions(cc.load_gold("train"), val)
    const = cc.evaluate(val, next(iter(base.values())))["metrics"]
    assert round(const["tag_f1"]["value"], 4) == 0.1080
    assert round(const["note_rouge_l"]["value"], 4) == 0.2468
    assert round(const["starting_position"]["value"], 4) == 0.2497
