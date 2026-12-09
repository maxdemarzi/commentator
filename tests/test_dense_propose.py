from eval.dense_propose import clean_window, merge_segments, to_timeline, windows
from timeline.validate import problems


def seg(start, end, position, holder=None, fine=None, confidence=0.8):
    return {"start": start, "end": end, "position": position, "fine": fine,
            "holder": holder, "confidence": confidence}


def test_windows_cover_video():
    assert windows(130, 60) == [(0, 60), (60, 120), (120, 130)]


def test_clean_fills_gaps_cuts_overlaps_and_clips():
    reply = {"segments": [seg(-5, 20, "standing", holder="A"),  # holder dropped: nobody holds standing
                          seg(25, 40, "closed_guard", "B"),      # gap 20-25 goes to standing
                          seg(35, 70, "mount", "A")],            # overlap cut, end clipped
             "events": []}
    segs, _ = clean_window(reply, 0, 60)
    assert [(s["start"], s["end"], s["position"], s["holder"]) for s in segs] == [
        (0, 25, "standing", None), (25, 40, "closed_guard", "B"), (40, 60, "mount", "A")]


def test_clean_missing_holder_and_wrong_fine():
    reply = {"segments": [seg(0, 10, "mount", None), seg(10, 20, "half_guard", "A", fine="mount")],
             "events": []}
    segs, _ = clean_window(reply, 0, 20)
    assert segs[0]["position"] == "unknown" and segs[0]["holder"] is None
    assert segs[1]["fine"] is None


def test_clean_empty_reply_is_unknown():
    segs, events = clean_window({"segments": [], "events": []}, 60, 120)
    assert segs == [seg(60, 120, "unknown", confidence=0.0)] and events == []


def test_clean_events_in_window_and_vocab():
    reply = {"segments": [], "events": [
        {"t": 70, "type": "sweep", "actor": "A", "detail": "not-a-slug", "confidence": 0.9},
        {"t": 65, "type": "takedown", "actor": "B", "detail": "double-leg-takedown", "confidence": 0.7},
        {"t": 120, "type": "mount", "actor": "A", "detail": None, "confidence": 0.5}]}
    _, events = clean_window(reply, 60, 120, frozenset({"double-leg-takedown"}))
    assert [(e["t"], e["detail"]) for e in events] == [(65, "double-leg-takedown"), (70, None)]


def test_merge_across_windows():
    merged = merge_segments([seg(0, 60, "standing", confidence=1.0), seg(60, 90, "standing", confidence=0.4),
                             seg(90, 120, "mount", "A")])
    assert [(s["start"], s["end"]) for s in merged] == [(0, 90), (90, 120)]
    assert merged[0]["confidence"] == 0.8


def test_timeline_is_valid():
    match = {"youtube_id": "HJaHI9pUZX4", "event": "Test GP", "ruleset": "ibjjf",
             "athletes": ["Ann", "Bea"]}
    segs, events = clean_window({"segments": [seg(0, 30, "standing"), seg(30, 60, "half_guard", "B")],
                                 "events": [{"t": 30, "type": "guard_pull", "actor": "B",
                                             "detail": None, "confidence": 0.9}]}, 0, 60)
    doc = to_timeline(match, {"A_appearance": "black shorts", "B_appearance": "white rash guard"},
                      segs, events, 60.0, 60, "llm:test", {})
    assert problems(doc) == []
