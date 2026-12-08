"""Serve an open VLM with vLLM on a RunPod GPU pod and run the clip baseline against it.

The pod only serves the model. Frames stay on this machine: baseline.local_vlm
sends them inline with each request through RunPod's HTTPS proxy, so there is
no upload step. The server is protected by a random API key generated per pod.

    uv run python -m baseline.runpod_vllm gpus             # availability and prices
    uv run python -m baseline.runpod_vllm run --limit 10   # smoke test, then terminate
    uv run python -m baseline.runpod_vllm run              # all val clips, then terminate
    uv run python -m baseline.runpod_vllm up / status / down   # manual control

`run` always terminates the pod when it finishes, fails or is interrupted, and
a watchdog terminates it when --max-cost is reached. Check `status` after an
abnormal exit anyway.

The RunPod key comes from RUNPOD_API_KEY, else this repo's .env, else
../pirata/.env (read at runtime, never copied).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import threading
import time
from pathlib import Path

import httpx
import runpod

from ingest.export_from_pirata import read_dotenv

REPO = Path(__file__).resolve().parent.parent
STATE_DIR = REPO / "data" / "runpod"  # gitignored: holds the pod's API key
DEFAULT_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8"
DEFAULT_IMAGE = "vllm/vllm-openai:latest"
# Cheapest first (community prices, Dec 2026): 48 GB cards fit the ~31 GB FP8
# weights. Ampere cards (A40, A6000) run FP8 as weight-only, which is slower but fine.
GPU_CANDIDATES = ("NVIDIA RTX A6000", "NVIDIA A40", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation",
                  "NVIDIA L40S", "NVIDIA A100 80GB PCIe")
PORT = 8000


def api_key() -> str:
    for source in (lambda: os.environ.get("RUNPOD_API_KEY"),
                   lambda: read_dotenv(REPO / ".env").get("RUNPOD_API_KEY"),
                   lambda: read_dotenv(REPO.parent / "pirata" / ".env").get("RUNPOD_API_KEY")):
        try:
            if key := source():
                return key
        except FileNotFoundError:
            continue
    sys.exit("RUNPOD_API_KEY not found in the environment, ./.env or ../pirata/.env")


def served_name(model: str) -> str:
    return model.split("/")[-1].lower()


def check_model_exists(model: str) -> None:
    r = httpx.get(f"https://huggingface.co/api/models/{model}", timeout=30)
    if r.status_code != 200:
        sys.exit(f"model {model!r} not found on Hugging Face (HTTP {r.status_code})")


def docker_args(model: str, max_model_len: int) -> str:
    # The image's entrypoint is `vllm serve`, so the model comes first.
    return " ".join([
        model, "--host 0.0.0.0", f"--port {PORT}",
        f"--served-model-name {served_name(model)}",
        f"--max-model-len {max_model_len}",
        "--limit-mm-per-prompt.image 8", "--limit-mm-per-prompt.video 0",
        "--gpu-memory-utilization 0.92",
    ])


def pod_field(pod: dict, *names):
    """The SDK's field names changed between versions (costPerHr -> cost, desiredStatus -> status)."""
    return next((pod[n] for n in names if pod.get(n) is not None), None)


def proxy_url(pod_id: str) -> str:
    return f"https://{pod_id}-{PORT}.proxy.runpod.net"


def state_path(name: str) -> Path:
    return STATE_DIR / f"{name}.json"


def save_state(name: str, state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_path(name).write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_state(name: str) -> dict:
    p = state_path(name)
    if not p.exists():
        sys.exit(f"no pod state at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def gpus(args) -> int:
    for gpu_id in GPU_CANDIDATES:
        try:
            g = runpod.get_gpu(gpu_id)
        except Exception as e:  # the SDK raises plain Exceptions for API errors
            print(f"{gpu_id:34s} error: {e}")
            continue
        price = g.get("price") or {}
        where = ", ".join(f"{d['id']}:{d['availability']}" for d in g.get("dataCenters") or []) or "none"
        print(f"{gpu_id:32s} {g.get('memory')} GB  secure ${price.get('secure')}/h  "
              f"community ${price.get('community')}/h  available: {where}")
    return 0


def up(args) -> dict:
    check_model_exists(args.model)
    vllm_key = secrets.token_urlsafe(32)
    last_error = None
    for gpu_id in ([args.gpu] if args.gpu else GPU_CANDIDATES):
        for cloud in ("COMMUNITY", "SECURE"):
            try:
                pod = runpod.create_pod(
                    name=f"commentator-{args.name}", image_name=args.image,
                    gpu_type_id=gpu_id, cloud_type=cloud, gpu_count=1,
                    container_disk_in_gb=80, volume_in_gb=0, start_ssh=False,
                    ports=f"{PORT}/http", env={"VLLM_API_KEY": vllm_key,
                                               "HF_HUB_ENABLE_HF_TRANSFER": "1"},
                    docker_args=docker_args(args.model, args.max_model_len),
                )
            except Exception as e:
                last_error = e
                print(f"  {gpu_id} ({cloud}): {e}", file=sys.stderr)
                continue
            state = {"pod_id": pod["id"], "gpu": gpu_id, "cloud": cloud, "model": args.model,
                     "served_name": served_name(args.model), "image": args.image,
                     "base_url": proxy_url(pod["id"]), "api_key": vllm_key,
                     "created_at": time.time(), "cost_per_hr": pod_field(pod, "cost", "costPerHr")}
            save_state(args.name, state)
            print(f"pod {pod['id']} on {gpu_id} ({cloud}), ${state['cost_per_hr']}/h", file=sys.stderr)
            try:
                wait_ready(state, args.ready_timeout)
            except BaseException:
                runpod.terminate_pod(state["pod_id"])
                state_path(args.name).unlink()
                print(f"terminated pod {state['pod_id']} (never became ready)", file=sys.stderr)
                raise
            return state
    sys.exit(f"no GPU available: {last_error}")


def wait_ready(state: dict, timeout_s: float) -> None:
    """Poll /v1/models until vLLM answers (image pull and model download take a while)."""
    t0 = time.time()
    headers = {"Authorization": f"Bearer {state['api_key']}"}
    while time.time() - t0 < timeout_s:
        try:
            r = httpx.get(state["base_url"] + "/v1/models", headers=headers, timeout=20)
            if r.status_code == 200:
                print(f"vLLM ready after {time.time() - t0:.0f} s: {state['base_url']}", file=sys.stderr)
                return
            note = f"HTTP {r.status_code}"
        except httpx.HTTPError as e:
            note = type(e).__name__
        pod = runpod.get_pod(state["pod_id"]) or {}
        print(f"  waiting ({time.time() - t0:.0f} s, {note}, pod {pod_field(pod, 'status', 'desiredStatus')})",
              file=sys.stderr)
        time.sleep(30)
    raise TimeoutError(f"vLLM not ready after {timeout_s:.0f} s; check the pod's logs in the RunPod console")


def down(args) -> int:
    state = load_state(args.name)
    runpod.terminate_pod(state["pod_id"])
    hours = (time.time() - state["created_at"]) / 3600
    cost = hours * (state.get("cost_per_hr") or 0)
    print(f"terminated pod {state['pod_id']} after {hours:.2f} h (about ${cost:.2f})", file=sys.stderr)
    state_path(args.name).unlink()
    return 0


def status(args) -> int:
    for p in runpod.get_pods():
        if p.get("name", "").startswith("commentator-"):
            print(f"{p['id']}  {p['name']}  {pod_field(p, 'status', 'desiredStatus')}  "
                  f"${pod_field(p, 'cost', 'costPerHr')}/h")
    return 0


def run(args) -> int:
    from baseline import local_vlm

    state = up(args)
    rate = state.get("cost_per_hr") or 0
    budget_s = args.max_cost / rate * 3600 if rate else args.max_hours * 3600
    budget_s = min(budget_s, args.max_hours * 3600)
    stop = threading.Event()

    def watchdog():
        if not stop.wait(budget_s - (time.time() - state["created_at"])):
            print(f"\nwatchdog: budget reached (${args.max_cost} / {args.max_hours} h), "
                  "terminating the pod", file=sys.stderr)
            runpod.terminate_pod(state["pod_id"])

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        os.environ["VLLM_API_KEY"] = state["api_key"]
        argv = ["--base-url", state["base_url"], "--model", state["served_name"],
                "--concurrency", str(args.concurrency), "--timeout", "300",
                "--image-format", "webp",
                "--run-name", args.run_name or state["served_name"]]
        if args.limit:
            argv += ["--limit", str(args.limit)]
        if args.conditioned:
            argv.append("--conditioned")
        return local_vlm.main(argv)
    finally:
        stop.set()
        down(args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["gpus", "up", "run", "status", "down"])
    ap.add_argument("--name", default="vllm", help="state file name, for more than one pod")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--gpu", help="one RunPod GPU type id instead of the candidate list")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--ready-timeout", type=float, default=2400, help="seconds to wait for vLLM")
    ap.add_argument("--max-cost", type=float, default=10.0, help="run: dollars before the watchdog terminates the pod")
    ap.add_argument("--max-hours", type=float, default=6.0, help="run: hours before the watchdog terminates the pod")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--conditioned", action="store_true")
    ap.add_argument("--run-name")
    args = ap.parse_args(argv)
    runpod.api_key = api_key()
    if args.command == "up":
        state = up(args)
        print(f"base url {state['base_url']}; API key in {state_path(args.name)}")
        return 0
    return {"gpus": gpus, "run": run, "status": status, "down": down}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
