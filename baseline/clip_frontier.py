"""Clip-level frontier-model baseline with Claude (plan Phase 1.1).

For each val clip, sends the 8 frames pirata's Run 1 used to Claude and asks
for pirata's target JSON under a strict JSON schema. The task (prompt, schema,
frames) is shared with the open-model backends in baseline.clip_task.

Fair-comparison rules:
  * The prompt is built from the train split only. Val is only predicted; test is refused.
  * One prediction per clip, no retries that look at labels.
  * By default no athlete or event metadata, as in Run 1. --conditioned adds
    the names and event pirata parsed from the video title.

Runs resume: clips already in the output file are skipped.

Usage:
  uv run python -m baseline.clip_frontier --dry-run      # print the prompt, no API call
  uv run python -m baseline.clip_frontier --limit 10     # smoke test
  uv run python -m baseline.clip_frontier                # all val clips with frames
  uv run python -m eval.clip_caption --baselines --only-predicted --pred out/baseline/<run>/preds_val.jsonl
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from baseline.clip_task import (
    DEFAULT_TAR,
    FRAME_INDICES,
    FRAME_SETS,
    FRAME_SIZE,
    REPO,
    build_task,
    clip_frames,
    clip_request_text,
    done_ids,
    select_clips,
)

# USD per million tokens, Claude Opus 5.5 (for the running cost estimate only).
PRICES = {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20}


def user_content(clip: dict, conditioned: bool, n_frames: int = 8) -> list[dict]:
    blocks: list[dict] = []
    for caption, data in clip_frames(clip, n_frames):
        blocks.append({"type": "text", "text": caption})
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/webp",
                                                   "data": base64.b64encode(data).decode()}})
    blocks.append({"type": "text", "text": clip_request_text(clip, conditioned)})
    return blocks


class Recorder:
    """Thread-safe append-only output plus running usage totals."""

    def __init__(self, out_dir):
        self.preds = out_dir / "preds_val.jsonl"
        self.usage_log = out_dir / "usage.jsonl"
        self.errors = out_dir / "errors.jsonl"
        self.lock = threading.Lock()
        self.totals = collections.Counter()

    def write(self, path, obj: dict) -> None:
        with self.lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def add_usage(self, clip_id: str, usage) -> None:
        u = {
            "input": usage.input_tokens or 0,
            "output": usage.output_tokens or 0,
            "cache_write": getattr(usage, "cache_creation_input_tokens", 0) or 0,
            "cache_read": getattr(usage, "cache_read_input_tokens", 0) or 0,
        }
        with self.lock:
            self.totals.update(u)
            self.totals["calls"] += 1
        self.write(self.usage_log, {"clip_id": clip_id, **u})

    def cost(self) -> float:
        return sum(self.totals[k] * PRICES[k] for k in PRICES) / 1e6


def predict(client, clip: dict, args, system: str, schema: dict):
    with client.beta.messages.stream(
        model=args.model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        thinking={"type": "adaptive"},
        output_config={"effort": args.effort, "format": {"type": "json_schema", "schema": schema}},
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        messages=[{"role": "user", "content": user_content(clip, args.conditioned, args.frames)}],
    ) as stream:
        return stream.get_final_message()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clip-level Claude baseline on pirata val clips.")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--conditioned", action="store_true", help="add athlete names and event to the prompt")
    ap.add_argument("--frames", type=int, choices=[8, 16], default=8,
                    help="frames per clip: pirata's 8, or all 16 (a superset) from ../bjj-coach")
    ap.add_argument("--outcome-prompt", choices=["v1", "v2"], default="v1",
                    help="v2 states how the outcome/credit labels were made, with train base rates")
    ap.add_argument("--limit", type=int, help="predict only the first N val clips (smoke test)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-cost", type=float, default=100.0, help="stop starting new calls past this estimated USD")
    ap.add_argument("--run-name", help="output folder name under out/baseline/ (default from settings)")
    ap.add_argument("--frames-tar", default=DEFAULT_TAR)
    ap.add_argument("--dry-run", action="store_true", help="print the system prompt; no API call")
    args = ap.parse_args(argv)

    vocab, system, schema = build_task(args.outcome_prompt, args.frames)
    clips, n_val = select_clips(args.limit, args.frames_tar, args.frames)
    print(f"{len(clips)} clips selected ({n_val} in val)", file=sys.stderr)

    if args.dry_run:
        print(system)
        img_tokens = FRAME_SIZE[0] * FRAME_SIZE[1] / 750 * args.frames
        print(f"\n--- system prompt ~{len(system) / 4:.0f} tokens (chars/4); images ~{img_tokens:.0f} tokens per clip;"
              f" {len(clips)} clips; schema has {len(vocab['tags'])} tags", file=sys.stderr)
        return 0

    import anthropic

    name = args.run_name or (
        f"{args.model}_{args.effort}" + ("_cond" if args.conditioned else "")
        + ("" if args.outcome_prompt == "v1" else f"_out{args.outcome_prompt}")
        + ("" if args.frames == 8 else f"_f{args.frames}"))
    out_dir = REPO / "out" / "baseline" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out_dir)
    (out_dir / "config.json").write_text(json.dumps({
        "backend": "anthropic", "model": args.model, "effort": args.effort, "conditioned": args.conditioned, "outcome_prompt": args.outcome_prompt,
        "frames": f"{args.frames} x {FRAME_SIZE[0]}x{FRAME_SIZE[1]} webp, indices {FRAME_SETS[args.frames][1]}",
        "system_prompt": system, "schema": schema,
    }, indent=2), encoding="utf-8")

    done = done_ids(rec.preds)
    todo = [c for c in clips if c["clip_id"] not in done]
    print(f"{len(done)} already predicted, {len(todo)} to go -> {out_dir}", file=sys.stderr)

    client = anthropic.Anthropic()
    stop = threading.Event()
    started = time.time()

    def work(clip: dict) -> str:
        if stop.is_set():
            return "skipped"
        try:
            msg = predict(client, clip, args, system, schema)
        except anthropic.APIStatusError as e:
            rec.write(rec.errors, {"clip_id": clip["clip_id"], "status": e.status_code, "error": str(e.message)})
            return "error"
        except anthropic.APIConnectionError as e:
            rec.write(rec.errors, {"clip_id": clip["clip_id"], "error": f"connection: {e}"})
            return "error"
        rec.add_usage(clip["clip_id"], msg.usage)
        if rec.cost() > args.max_cost:
            stop.set()
        text = next((b.text for b in msg.content if b.type == "text"), None)
        if msg.stop_reason != "end_turn" or text is None:
            rec.write(rec.errors, {"clip_id": clip["clip_id"], "stop_reason": msg.stop_reason,
                                   "stop_details": str(getattr(msg, "stop_details", None))})
            return "error"
        try:
            pred = json.loads(text)
        except json.JSONDecodeError:
            rec.write(rec.errors, {"clip_id": clip["clip_id"], "error": "invalid JSON", "raw": text})
            return "error"
        rec.write(rec.preds, {"clip_id": clip["clip_id"], **pred, "model": msg.model})
        return "ok"

    status = collections.Counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(work, c) for c in todo]
        for n, f in enumerate(as_completed(futures), 1):
            status[f.result()] += 1
            if n % 20 == 0 or n == len(futures):
                t = rec.totals
                print(f"  {n}/{len(futures)}  {dict(status)}  ~${rec.cost():.2f}  "
                      f"in {t['input']} out {t['output']} cache r/w {t['cache_read']}/{t['cache_write']}  "
                      f"{time.time() - started:.0f}s", file=sys.stderr)

    if stop.is_set():
        print(f"stopped at the --max-cost limit (${args.max_cost:.2f}); rerun to resume", file=sys.stderr)
    print(f"done: {dict(status)}, estimated cost ${rec.cost():.2f}, predictions in {rec.preds}")
    return 0 if not status["error"] else 2


if __name__ == "__main__":
    sys.exit(main())
