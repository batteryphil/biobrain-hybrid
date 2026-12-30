#!/usr/bin/env python3
"""Zero-VRAM live dashboard relay: pushes /api/status JSON to an unlisted GitHub Gist."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path

SANITIZE_PREFIXES = (
    str(Path(__file__).resolve().parent.parent) + "/",
)


def _sanitize_status(raw: str) -> str:
    for pfx in SANITIZE_PREFIXES:
        raw = raw.replace(pfx, "")
    data = json.loads(raw)
    return json.dumps(data, separators=(",", ":"))


def _meaningful_digest(data: dict) -> str:
    key = {
        "step": (data.get("latest") or {}).get("step"),
        "eval_n": len(data.get("evals") or []),
        "ws_step": ((data.get("word_salad") or {}).get("latest") or {}).get("step"),
        "alive": (data.get("proc") or {}).get("alive"),
        "pid": (data.get("proc") or {}).get("pid"),
        "ckpt_n": len(data.get("checkpoints") or []),
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()


def push_once(
    url: str,
    gist_id: str,
    last_hash: str,
    last_push_ts: float,
    heartbeat: float,
) -> tuple[str, float, str]:
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=8) as resp:
        raw = resp.read().decode("utf-8")
    compact = _sanitize_status(raw)
    data = json.loads(compact)
    digest = _meaningful_digest(data)
    now = time.monotonic()
    if digest == last_hash and (now - last_push_ts) < heartbeat:
        return last_hash, last_push_ts, "unchanged"

    step = (data.get("latest") or {}).get("step", "?")
    reason = "change" if digest != last_hash else "heartbeat"
    payload = json.dumps({"files": {"status.json": {"content": compact}}}).encode("utf-8")
    r = subprocess.run(
        ["gh", "api", "-X", "PATCH", f"/gists/{gist_id}", "--input", "-"],
        input=payload,
        capture_output=True,
        timeout=20,
    )
    if r.returncode != 0:
        err = (r.stderr or r.stdout or b"").decode("utf-8", errors="replace").strip()[:200]
        raise RuntimeError(f"gh api PATCH failed ({r.returncode}): {err}")
    dt = time.perf_counter() - t0
    kb = len(compact) / 1024.0
    print(f"[LivePub] pushed ({reason}) step={step} ({kb:.1f} KB) in {dt:.2f}s", flush=True)
    return digest, now, "pushed"


def main() -> None:
    p = argparse.ArgumentParser(description="BioBrain-Hybrid GitHub Gist live status publisher")
    p.add_argument("--url", default="http://127.0.0.1:4195/api/status")
    p.add_argument("--gist-id-file", default=str(Path.home() / ".config/biobrain-live/gist_id"))
    p.add_argument("--interval", type=float, default=30.0)
    p.add_argument("--heartbeat", type=float, default=600.0)
    args = p.parse_args()

    gist_id = Path(args.gist_id_file).read_text(encoding="utf-8").strip()
    if not gist_id:
        raise ValueError(f"Empty gist id in {args.gist_id_file}")
    print(
        f"[LivePub] Publishing {args.url} -> gist {gist_id} (poll {args.interval:.0f}s, heartbeat {args.heartbeat:.0f}s, 0 MB VRAM)",
        flush=True,
    )

    last_hash = ""
    last_push_ts = 0.0
    while True:
        sleep_sec = args.interval
        try:
            last_hash, last_push_ts, _ = push_once(
                args.url, gist_id, last_hash, last_push_ts, args.heartbeat
            )
        except Exception as e:
            msg = str(e)
            print(f"[LivePub] WARN: {msg}", flush=True)
            if "rate limit" in msg.lower():
                sleep_sec = 300.0
                print(f"[LivePub] backing off {sleep_sec:.0f}s for GitHub rate limit", flush=True)
        time.sleep(sleep_sec)


if __name__ == "__main__":
    main()
