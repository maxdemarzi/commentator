"""Clip-level baseline with an open-weight vision model behind an
OpenAI-compatible chat endpoint: Ollama on this desktop, or vLLM / SGLang
(e.g. on RunPod). Same task, prompt, schema and frames as the Claude baseline
(baseline.clip_task), so the numbers are directly comparable.

The endpoint must support response_format json_schema (constrained decoding);
Ollama and vLLM both do. Frames are converted from WebP to PNG, because some
servers' image decoders do not read WebP.

Ollama setup (once): the default context window can be too small for 8 frames
plus the prompt, so create a copy of the model with a larger one:
    ollama pull qwen3-vl:8b-instruct
    uv run python -m baseline.local_vlm --make-ollama-model

Usage:
  uv run python -m baseline.local_vlm --limit 10                  # smoke test, timed
  uv run python -m baseline.local_vlm                             # all val clips with frames
  uv run python -m baseline.local_vlm --base-url http://<pod>:8000 --model Qwen/Qwen3-VL-30B-A3B-Instruct --concurrency 16
"""

from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from PIL import Image

from baseline.clip_task import DEFAULT_TAR, FRAME_INDICES, REPO, build_task, clip_frames, clip_request_text, done_ids, select_clips

OLLAMA_BASE = "qwen3-vl:8b-instruct"
OLLAMA_MODEL = "commentator-qwen3-vl-8b"  # OLLAMA_BASE with a larger context window
OLLAMA_NUM_CTX = 16384  # each request is ~11.7k prompt tokens (8 images + prompt)


def make_ollama_model() -> None:
    modelfile = f"FROM {OLLAMA_BASE}\nPARAMETER num_ctx {OLLAMA_NUM_CTX}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False) as fh:
        fh.write(modelfile)
    subprocess.run(["ollama", "create", OLLAMA_MODEL, "-f", fh.name], check=True)
    Path(fh.name).unlink(missing_ok=True)
    print(f"created {OLLAMA_MODEL} ({OLLAMA_BASE}, num_ctx {OLLAMA_NUM_CTX})")


def png_data_url(webp: bytes) -> str:
    buf = io.BytesIO()
    Image.open(io.BytesIO(webp)).convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def webp_data_url(webp: bytes) -> str:
    # Same decoded pixels as the PNG route (PNG is lossless), about 5x smaller.
    return "data:image/webp;base64," + base64.b64encode(webp).decode()


def request_body(clip: dict, args, system: str, schema: dict) -> dict:
    encode = webp_data_url if args.image_format == "webp" else png_data_url
    content: list[dict] = []
    for caption, data in clip_frames(clip, args.frames):
        content.append({"type": "text", "text": caption})
        content.append({"type": "image_url", "image_url": {"url": encode(data)}})
    content.append({"type": "text", "text": clip_request_text(clip, args.conditioned)})
    return {
        "model": args.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "clip_label", "schema": schema, "strict": True}},
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }


def check_prediction(pred: dict, schema: dict) -> str | None:
    """Return a problem description if the JSON does not fit the schema."""
    props = schema["properties"]
    for field in schema["required"]:
        if field not in pred:
            return f"missing {field}"
    for field, spec in props.items():
        if "enum" in spec and pred[field] not in spec["enum"]:
            return f"{field}={pred[field]!r} not in vocabulary"
    bad = [t for t in pred["tags"] if t not in props["tags"]["items"]["enum"]]
    return f"unknown tags {bad}" if bad else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clip-level open-model baseline on pirata val clips.")
    ap.add_argument("--base-url", default="http://localhost:11434", help="server root (Ollama default)")
    ap.add_argument("--model", default=OLLAMA_MODEL)
    ap.add_argument("--conditioned", action="store_true", help="add athlete names and event to the prompt")
    ap.add_argument("--frames", type=int, choices=[8, 16], default=8,
                    help="frames per clip: pirata's 8, or all 16 (a superset) from ../bjj-coach")
    ap.add_argument("--outcome-prompt", choices=["v1", "v2"], default="v1",
                    help="v2 states how the outcome/credit labels were made, with train base rates")
    ap.add_argument("--limit", type=int, help="predict only the first N val clips (smoke test)")
    ap.add_argument("--concurrency", type=int, default=1, help="parallel requests (raise for vLLM)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    ap.add_argument("--run-name", help="output folder under out/baseline/ (default from model)")
    ap.add_argument("--frames-tar", default=DEFAULT_TAR)
    ap.add_argument("--image-format", choices=["png", "webp"], default="png",
                    help="png for Ollama; webp (identical pixels, smaller) for vLLM")
    ap.add_argument("--api-key-env", default="VLLM_API_KEY",
                    help="environment variable holding the server's API key, sent as a bearer token if set")
    ap.add_argument("--make-ollama-model", action="store_true", help=f"create {OLLAMA_MODEL} in Ollama and exit")
    args = ap.parse_args(argv)

    if args.make_ollama_model:
        make_ollama_model()
        return 0

    vocab, system, schema = build_task(args.outcome_prompt, args.frames)
    clips, n_val = select_clips(args.limit, args.frames_tar, args.frames)

    name = args.run_name or (
        re.sub(r"[^A-Za-z0-9._-]+", "_", args.model) + ("_cond" if args.conditioned else "")
        + ("" if args.outcome_prompt == "v1" else f"_out{args.outcome_prompt}")
        + ("" if args.frames == 8 else f"_f{args.frames}"))
    out_dir = REPO / "out" / "baseline" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path, errors_path, timing_path = (out_dir / f for f in ("preds_val.jsonl", "errors.jsonl", "timing.jsonl"))
    (out_dir / "config.json").write_text(json.dumps({
        "backend": "openai-compatible", "base_url": args.base_url, "model": args.model,
        "conditioned": args.conditioned, "outcome_prompt": args.outcome_prompt, "temperature": args.temperature, "max_tokens": args.max_tokens,
        "frames": f"{args.frames} frames per clip, sent as {args.image_format.upper()}", "system_prompt": system, "schema": schema,
    }, indent=2), encoding="utf-8")

    done = done_ids(preds_path)
    todo = [c for c in clips if c["clip_id"] not in done]
    print(f"{len(clips)} clips selected ({n_val} in val); {len(done)} done, {len(todo)} to go -> {out_dir}",
          file=sys.stderr)

    lock = threading.Lock()

    def write(path: Path, obj: dict) -> None:
        with lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    key = os.environ.get(args.api_key_env)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    client = httpx.Client(base_url=args.base_url, timeout=args.timeout, headers=headers)
    url = "/v1/chat/completions"

    def work(clip: dict) -> tuple[str, float]:
        t0 = time.time()
        try:
            r = client.post(url, json=request_body(clip, args, system, schema))
            r.raise_for_status()
            resp = r.json()
        except (httpx.HTTPError, ValueError) as e:
            detail = getattr(getattr(e, "response", None), "text", "")[:500]
            write(errors_path, {"clip_id": clip["clip_id"], "error": f"{type(e).__name__}: {e}", "detail": detail})
            return "error", time.time() - t0
        secs = time.time() - t0
        choice = resp["choices"][0]
        text = choice["message"].get("content") or ""
        usage = resp.get("usage", {})
        write(timing_path, {"clip_id": clip["clip_id"], "seconds": round(secs, 2),
                            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                            "finish_reason": choice.get("finish_reason")})
        try:
            pred = json.loads(text)
        except json.JSONDecodeError:
            write(errors_path, {"clip_id": clip["clip_id"], "error": "invalid JSON",
                                "finish_reason": choice.get("finish_reason"), "raw": text[:2000]})
            return "error", secs
        if problem := check_prediction(pred, schema):
            write(errors_path, {"clip_id": clip["clip_id"], "error": problem, "raw": text[:2000]})
            return "error", secs
        write(preds_path, {"clip_id": clip["clip_id"], **{k: pred[k] for k in schema["required"]}, "model": args.model})
        return "ok", secs

    status, started, secs_total = collections.Counter(), time.time(), 0.0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(work, c) for c in todo]
        for n, f in enumerate(as_completed(futures), 1):
            s, secs = f.result()
            status[s] += 1
            secs_total += secs
            if n % 10 == 0 or n == len(futures) or n <= 3:
                wall = time.time() - started
                eta = wall / n * (len(futures) - n)
                print(f"  {n}/{len(futures)}  {dict(status)}  {secs:.1f}s this clip, "
                      f"{wall / n:.1f}s/clip wall, eta {eta / 60:.0f} min", file=sys.stderr)

    print(f"done: {dict(status)} in {(time.time() - started) / 60:.1f} min; predictions in {preds_path}")
    return 0 if not status["error"] else 2


if __name__ == "__main__":
    sys.exit(main())
