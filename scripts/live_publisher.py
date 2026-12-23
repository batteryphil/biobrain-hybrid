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
    "/home/phil/.gemini/antigravity/scratch/biobrain-hybrid/",
)


def _sanitize_status(raw: str) -> str:
    for pfx in SANITIZE_PREFIXES:
        raw = raw.replace(pfx, "")
    data = json.loads(raw)
    return json.dumps(data, separators=(",", ":"))


def push_once(url: str, gist_id: str, last_hash: str) -> tuple[str, str]:
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=8) as resp:
        raw = resp.read().decode("utf-8")
    compact = _sanitize_status(raw)
    digest = hashlib.sha256(compact.encode("utf-8")).hexdigest()
    if digest == last_hash:
        return last_hash, "unchanged"

    data = json.loads(compact)
    step = (data.get("latest") or {}).get("step", "?")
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
    print(f"[LivePub] pushed step={step} ({kb:.1f} KB) in {dt:.2f}s", flush=True)
    return digest, "pushed"


def main() -> None:
    p = argparse.ArgumentParser(description="BioBrain-Hybrid GitHub Gist live status publisher")
    p.add_argument("--url", default="http://127.0.0.1:4195/api/status")
    p.add_argument("--gist-id-file", default="/home/phil/.config/biobrain-live/gist_id")
    p.add_argument("--interval", type=float, default=30.0)
    args = p.parse_args()

    gist_id = Path(args.gist_id_file).read_text(encoding="utf-8").strip()
    if not gist_id:
        raise ValueError(f"Empty gist id in {args.gist_id_file}")
    print(f"[LivePub] Publishing {args.url} -> gist {gist_id} every {args.interval:.0f}s (0 MB VRAM)", flush=True)

    last_hash = ""
    while True:
        try:
            last_hash, _ = push_once(args.url, gist_id, last_hash)
        except Exception as e:
            print(f"[LivePub] WARN: {e}", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
