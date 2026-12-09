"""Download full match videos for a split (Phase 0.3), politely.

Ports pirata's YouTube anti-blocking recipe (../pirata/MATCH_CAPTIONING_PLAN.md):
- one yt-dlp process at a time, never concurrent;
- a random 30-60 s pause between videos (pirata measured blocks at ~50-55
  videos/hour with shorter pauses);
- a download archive, so a finished video is never requested again;
- `--js-runtimes node`, so yt-dlp uses the full web client;
- optional cookies (YTDLP_COOKIES or ~/.config/yt-dlp/youtube-cookies.txt);
  per pirata, use a throwaway account's youtube.com cookies only;
- circuit breaker: on a bot check or HTTP 429, park for 45 min, then probe once;
  a second block stops the run.

Videos are copyrighted footage downloaded for private research only. They live
in data/video/ (gitignored) and are never published.

    uv run python -m ingest.fetch --split val [--first-clips 200] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VIDEO_DIR = REPO / "data" / "video"
BLOCKED = re.compile(r"confirm you.{0,3}re not a bot|HTTP Error 429|Too Many Requests|LOGIN_REQUIRED", re.I)
GONE = re.compile(r"Video unavailable|Private video|has been removed|account .* terminated|"
                  r"copyright claim|not available in your country|members-only", re.I)
FORMAT = "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/bv*[height<=720]+ba/b[height<=720]"


def video_order(split: str, first_clips: int) -> list[str]:
    """Split's youtube_ids, those behind the first `first_clips` clips (SFT order) first."""
    from eval.clip_caption import load_gold
    gold = load_gold(split)
    order: list[str] = []
    for i, c in enumerate(gold):
        if i < first_clips and c["youtube_id"] not in order:
            order.append(c["youtube_id"])
    order += sorted({c["youtube_id"] for c in gold} - set(order))
    return order


def cookies_path() -> Path | None:
    p = Path(os.environ.get("YTDLP_COOKIES") or Path.home() / ".config" / "yt-dlp" / "youtube-cookies.txt")
    return p if p.is_file() else None


def download(yid: str, out_dir: Path, archive: Path, cookies: Path | None) -> tuple[str, str]:
    # The project's own yt-dlp (pinned in uv.lock with yt-dlp-ejs and the bgutil
    # plugin, which talks to the bgutil-provider container on 127.0.0.1:4416).
    cmd = [sys.executable, "-m", "yt_dlp", "--js-runtimes", "node", "-f", FORMAT, "--merge-output-format", "mp4",
           "--write-info-json", "--no-playlist", "--no-warnings", "--no-progress",
           "--download-archive", str(archive), "-o", str(out_dir / "%(id)s.%(ext)s")]
    if cookies:
        cmd += ["--cookies", str(cookies)]
    cmd.append(f"https://www.youtube.com/watch?v={yid}")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    err = (r.stderr or "")[-2000:]
    if r.returncode == 0 and (out_dir / f"{yid}.mp4").is_file():
        return "ok", ""
    if BLOCKED.search(err):
        return "blocked", err
    if GONE.search(err):
        return "gone", err
    return "error", err


def record(path: Path, obj: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")


def describe(out_dir: Path, yid: str) -> dict:
    info = json.loads((out_dir / f"{yid}.info.json").read_text(encoding="utf-8"))
    return {"youtube_id": yid, "title": info.get("title"), "duration": info.get("duration"),
            "height": info.get("height"), "fps": info.get("fps"),
            "bytes": (out_dir / f"{yid}.mp4").stat().st_size}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["train", "val"],
                    help="test videos are fetched only for the final sealed run, not here")
    ap.add_argument("--first-clips", type=int, default=0, help="fetch videos behind the first N clips first")
    ap.add_argument("--limit", type=int, help="stop after N videos")
    ap.add_argument("--min-sleep", type=float, default=30.0)
    ap.add_argument("--max-sleep", type=float, default=60.0)
    ap.add_argument("--park-minutes", type=float, default=45.0)
    args = ap.parse_args(argv)

    out_dir = VIDEO_DIR / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    archive, manifest, failures = (out_dir / f for f in ("archive.txt", "manifest.jsonl", "failures.jsonl"))
    gone = set()
    if failures.exists():  # skip only videos that are gone for good; retry errors
        rows = [json.loads(l) for l in failures.open(encoding="utf-8")]
        gone = {r["youtube_id"] for r in rows if r["status"] == "gone"}
    cookies = cookies_path()

    order = video_order(args.split, args.first_clips)
    todo = [y for y in order if not (out_dir / f"{y}.mp4").is_file() and y not in gone]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(order)} {args.split} videos, {len(todo)} to fetch; cookies: {'yes' if cookies else 'no'}",
          file=sys.stderr, flush=True)

    counts = {"ok": 0, "gone": 0, "error": 0}
    for n, yid in enumerate(todo, 1):
        if n > 1:
            time.sleep(random.uniform(args.min_sleep, args.max_sleep))
        status, err = download(yid, out_dir, archive, cookies)
        if status == "blocked":
            print(f"  blocked at {yid}; parking {args.park_minutes:g} min", file=sys.stderr, flush=True)
            time.sleep(args.park_minutes * 60)
            status, err = download(yid, out_dir, archive, cookies)
            if status == "blocked":
                print("  still blocked after parking; stopping. Rerun later to resume.", file=sys.stderr)
                break
        counts[status] = counts.get(status, 0) + 1
        if status == "ok":
            record(manifest, describe(out_dir, yid))
        else:
            record(failures, {"youtube_id": yid, "status": status, "stderr": err[-500:]})
        print(f"  {n}/{len(todo)} {yid} {status}  {counts}", file=sys.stderr, flush=True)
    print(f"done: {counts}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
