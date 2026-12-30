#!/usr/bin/env python3
"""Zero-VRAM mobile-first live training dashboard for BioBrain-Hybrid Loop-150M.

Pure Python stdlib HTTP server reading train.log, metrics.jsonl, run_meta.json,
checkpoint directory, and cached rocm-smi telemetry (3s TTL).
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

STEP_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s+\(\s*([\d.]+)M\)\s+\|\s+(\S+)\s+\|\s+"
    r"ntp=([\d.]+)\s+\(p1=([\d.]+)\s+p2=([\d.]+)\)\s+\|\s+"
    r"jepa=([\d.]+)\s+\(λ=([\d.]+)\)\s+\|\s+"
    r"lr=([\deE.+-]+)\s+vg=([\d.]+)\s+flip=([\d.]+)%\s+\|\s+"
    r"([\d,]+)\s+tok/s\s+\|\s+ETA=([\d.]+)h\s+\|\s+(\d+)\s+MB"
)
RAILS_RE = re.compile(r"\[Rails\]\s+step=([\d,]+)\s+rebalanced=(\d+)")

_GPU_CACHE_LOCK = threading.Lock()
_GPU_CACHE: Dict[str, Any] = {"ts": 0.0, "data": {}}
_WS_STATE: Dict[str, Any] = {"running": False, "last_err": None}
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENV_PY = Path(os.environ.get("BIOBRAIN_PYTHON", sys.executable))


def _word_salad_watcher(run_dir: Path, poll_sec: float = 20.0) -> None:
    script = _REPO_ROOT / "scripts" / "word_salad_cpu.py"
    best = run_dir / "best_bf16.pt"
    out = run_dir / "word_salad.json"
    while True:
        try:
            if best.exists() and script.exists() and _VENV_PY.exists():
                b_mtime = best.stat().st_mtime
                prev_mtime = 0.0
                if out.exists():
                    try:
                        prev = json.loads(out.read_text(encoding="utf-8"))
                        prev_mtime = float((prev.get("latest") or {}).get("ckpt_mtime", 0.0))
                    except Exception:
                        prev_mtime = 0.0
                if abs(b_mtime - prev_mtime) > 1.0 and (time.time() - b_mtime) >= 2.0:
                    _WS_STATE["running"] = True
                    _WS_STATE["last_err"] = None
                    env = dict(os.environ)
                    env["HIP_VISIBLE_DEVICES"] = ""
                    env["CUDA_VISIBLE_DEVICES"] = ""
                    env["PYTHONPATH"] = str(_REPO_ROOT)
                    r = subprocess.run(
                        ["nice", "-n", "15", str(_VENV_PY), str(script), "--run-dir", str(run_dir)],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    if r.returncode != 0:
                        _WS_STATE["last_err"] = (r.stderr or r.stdout or "failed")[-200:].strip()
                    _WS_STATE["running"] = False
        except Exception as e:
            _WS_STATE["running"] = False
            _WS_STATE["last_err"] = str(e)[:200]
        time.sleep(poll_sec)


def _read_gpu_stats(ttl_sec: float = 3.0) -> Dict[str, Any]:
    now = time.time()
    with _GPU_CACHE_LOCK:
        if now - _GPU_CACHE["ts"] < ttl_sec and _GPU_CACHE["data"]:
            return dict(_GPU_CACHE["data"])

    data: Dict[str, Any] = {
        "gpu_busy_pct": None,
        "temp_edge_c": None,
        "temp_junction_c": None,
        "temp_mem_c": None,
        "vram_used_gb": None,
        "vram_total_gb": None,
    }
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showuse", "--showtemp", "--showmeminfo", "vram", "--json"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        )
        j = json.loads(out)
        card = j.get("card0") or next(iter(j.values()), {})
        if isinstance(card, dict):
            def _f(k: str) -> Optional[float]:
                v = card.get(k)
                try:
                    return float(v) if v is not None else None
                except (ValueError, TypeError):
                    return None

            data["gpu_busy_pct"] = _f("GPU use (%)")
            data["temp_edge_c"] = _f("Temperature (Sensor edge) (C)")
            data["temp_junction_c"] = _f("Temperature (Sensor junction) (C)")
            data["temp_mem_c"] = _f("Temperature (Sensor memory) (C)")
            used_b = _f("VRAM Total Used Memory (B)")
            tot_b = _f("VRAM Total Memory (B)")
            if used_b is not None:
                data["vram_used_gb"] = round(used_b / (1024 ** 3), 2)
            if tot_b is not None:
                data["vram_total_gb"] = round(tot_b / (1024 ** 3), 2)
    except Exception:
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--showuse", "--showtemp", "--showmeminfo", "vram"],
                stderr=subprocess.DEVNULL,
                timeout=3,
                text=True,
            )
            m = re.search(r"GPU use \(%\):\s*([\d.]+)", out)
            if m:
                data["gpu_busy_pct"] = float(m.group(1))
            for key, pat in [
                ("temp_edge_c", r"Sensor edge\) \(C\):\s*([\d.]+)"),
                ("temp_junction_c", r"Sensor junction\) \(C\):\s*([\d.]+)"),
                ("temp_mem_c", r"Sensor memory\) \(C\):\s*([\d.]+)"),
            ]:
                m = re.search(pat, out)
                if m:
                    data[key] = float(m.group(1))
            mu = re.search(r"VRAM Total Used Memory \(B\):\s*(\d+)", out)
            mt = re.search(r"VRAM Total Memory \(B\):\s*(\d+)", out)
            if mu:
                data["vram_used_gb"] = round(int(mu.group(1)) / (1024 ** 3), 2)
            if mt:
                data["vram_total_gb"] = round(int(mt.group(1)) / (1024 ** 3), 2)
        except Exception:
            pass

    with _GPU_CACHE_LOCK:
        _GPU_CACHE["ts"] = now
        _GPU_CACHE["data"] = dict(data)
    return data


def _read_proc_status(run_dir: Path) -> Dict[str, Any]:
    pid_file = run_dir / "train.pid"
    info: Dict[str, Any] = {"pid": None, "alive": False, "elapsed": "—", "cpu_pct": None, "mem_pct": None}
    if not pid_file.exists():
        return info
    try:
        pid = int(pid_file.read_text().strip())
        info["pid"] = pid
        out = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "etime=,pcpu=,pmem="],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        if out:
            parts = out.split()
            info["alive"] = True
            info["elapsed"] = parts[0] if len(parts) > 0 else "—"
            info["cpu_pct"] = float(parts[1]) if len(parts) > 1 else None
            info["mem_pct"] = float(parts[2]) if len(parts) > 2 else None
    except Exception:
        pass
    return info


def build_status(run_dir: Path) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            pass

    steps: List[Dict[str, Any]] = []
    rails_last: Optional[Dict[str, Any]] = None
    log_tail: List[str] = []
    log_path = run_dir / "train.log"
    if log_path.exists():
        lines = log_path.read_text(errors="replace").splitlines()
        log_tail = lines[-25:]
        for line in lines:
            m = STEP_RE.search(line)
            if m:
                steps.append(
                    {
                        "step": int(m.group(1)),
                        "total_steps": int(m.group(2)),
                        "tokens_m": float(m.group(3)),
                        "stage": m.group(4),
                        "ntp": float(m.group(5)),
                        "p1": float(m.group(6)),
                        "p2": float(m.group(7)),
                        "jepa": float(m.group(8)),
                        "lam": float(m.group(9)),
                        "lr": float(m.group(10)),
                        "vg": float(m.group(11)),
                        "flip_pct": float(m.group(12)),
                        "tok_s": int(m.group(13).replace(",", "")),
                        "eta_h": float(m.group(14)),
                        "vram_alloc_mb": int(m.group(15)),
                    }
                )
            rm = RAILS_RE.search(line)
            if rm:
                rails_last = {
                    "step": int(rm.group(1).replace(",", "")),
                    "rebalanced": int(rm.group(2)),
                }

    evals: List[Dict[str, Any]] = []
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        for line in metrics_path.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                evals.append(json.loads(line))
            except Exception:
                pass

    ckpts: List[Dict[str, Any]] = []
    if run_dir.exists():
        for p in sorted(run_dir.glob("*.pt")):
            try:
                st = p.stat()
                ckpts.append(
                    {
                        "name": p.name,
                        "size_mb": round(st.st_size / (1024 ** 2), 1),
                        "updated": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%b %d %H:%M"),
                    }
                )
            except Exception:
                pass

    proc = _read_proc_status(run_dir)
    gpu = _read_gpu_stats()
    latest = steps[-1] if steps else None
    latest_eval = evals[-1] if evals else None
    best_eval = min(evals, key=lambda e: e.get("val_p2_ppl", 1e18)) if evals else None

    target_steps = int(meta.get("args", {}).get("steps") or (latest["total_steps"] if latest else 122070))
    target_tokens_b = float(meta.get("total_target_tokens", 3_000_000_000)) / 1e9
    pct_done = round((latest["step"] / max(1, target_steps)) * 100.0, 2) if latest else 0.0

    finish_str = "—"
    if latest and latest["eta_h"] > 0:
        eta_dt = datetime.datetime.now() + datetime.timedelta(hours=latest["eta_h"])
        finish_str = eta_dt.strftime("%a %b %d, %I:%M %p")

    if latest_eval:
        rank = latest_eval.get("eff_rank", 0)
        cos = latest_eval.get("cos_offdiag", 1)
        jepa_status = "HEALTHY" if (rank >= 25 and cos <= 0.55) else "WATCH"
    elif latest and latest["lam"] > 0:
        jepa_status = "ACTIVE"
    else:
        jepa_status = "WARMING UP"

    # Downsample step series if it grows large over 3 days (keep ~160 points max)
    if len(steps) > 160:
        stride = max(1, len(steps) // 160)
        chart_steps = steps[::stride]
        if chart_steps[-1]["step"] != steps[-1]["step"]:
            chart_steps.append(steps[-1])
    else:
        chart_steps = steps

    ws_data: Dict[str, Any] = {}
    ws_path = run_dir / "word_salad.json"
    if ws_path.exists():
        try:
            ws_data = json.loads(ws_path.read_text(encoding="utf-8"))
        except Exception:
            ws_data = {}

    return {
        "server_time": datetime.datetime.now().strftime("%b %d, %I:%M:%S %p"),
        "run_name": run_dir.name,
        "preset": meta.get("args", {}).get("preset", "loop_150m"),
        "params_m": round(meta.get("params", {}).get("total", 148_710_000) / 1e6, 2),
        "kv_kb_tok": meta.get("kv_cache_kb_per_tok", 6.0),
        "target_steps": target_steps,
        "target_tokens_b": round(target_tokens_b, 2),
        "pct_done": pct_done,
        "finish_local": finish_str,
        "proc": proc,
        "gpu": gpu,
        "latest": latest,
        "latest_eval": latest_eval,
        "best_eval": best_eval,
        "jepa_status": jepa_status,
        "rails_last": rails_last,
        "chart_steps": chart_steps,
        "evals": evals,
        "checkpoints": ckpts,
        "log_tail": log_tail,
        "word_salad": {
            "generating": _WS_STATE["running"],
            "last_err": _WS_STATE["last_err"],
            "latest": ws_data.get("latest"),
            "history": ws_data.get("history", []),
        },
    }


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>BioBrain-Hybrid Live</title>
<style>
  :root {
    --bg: #0b1017;
    --card: #131b26;
    --border: #223042;
    --text: #e6edf5;
    --muted: #8b9bb0;
    --green: #34d399;
    --cyan: #38bdf8;
    --amber: #fbbf24;
    --purple: #a78bfa;
    --red: #f87171;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    padding: 12px 12px 36px;
    max-width: 720px;
    margin: 0 auto;
    -webkit-font-smoothing: antialiased;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
  }
  .title-wrap h1 { font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }
  .title-wrap .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .status-row { display: flex; align-items: center; gap: 8px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 10px; border-radius: 999px; font-size: 11px; font-weight: 700;
    border: 1px solid var(--border); background: #0f1722;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.off { background: var(--red); box-shadow: 0 0 8px var(--red); }
  button.refresh {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  button.refresh:active { transform: scale(0.96); }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 13px; margin-bottom: 10px;
  }
  .hero-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap; }
  .big-pct { font-size: 28px; font-weight: 800; color: var(--green); line-height: 1; }
  .stage-badge {
    font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 6px;
    background: rgba(56,189,248,0.14); color: var(--cyan); border: 1px solid rgba(56,189,248,0.3);
  }
  .bar-bg {
    height: 12px; border-radius: 999px; background: #0a0f16; border: 1px solid var(--border);
    overflow: hidden; margin: 10px 0 8px;
  }
  .bar-fill {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #10b981, #38bdf8);
    transition: width 0.5s ease;
  }
  .bar-fill.vram { background: linear-gradient(90deg, #38bdf8, #a78bfa); }
  .hero-meta {
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px;
    font-size: 12px; color: var(--muted);
  }
  .hero-meta b { color: var(--text); }
  .grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; margin-bottom: 10px;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 11px 12px;
  }
  .kpi .lbl { font-size: 11px; color: var(--muted); margin-bottom: 4px; display: flex; justify-content: space-between; }
  .kpi .val { font-size: 20px; font-weight: 750; line-height: 1.15; letter-spacing: -0.01em; }
  .kpi .det { font-size: 11px; color: var(--muted); margin-top: 4px; line-height: 1.3; }
  .ok { color: var(--green); }
  .cy { color: var(--cyan); }
  .am { color: var(--amber); }
  .pu { color: var(--purple); }
  .rd { color: var(--red); }
  .chart-title {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; font-weight: 700; margin-bottom: 6px;
  }
  .legend { display: flex; gap: 10px; font-size: 11px; color: var(--muted); font-weight: 500; }
  .sw { display: inline-block; width: 10px; height: 3px; vertical-align: middle; margin-right: 4px; border-radius: 2px; }
  svg.chart { width: 100%; height: 150px; display: block; background: #0c121a; border-radius: 8px; border: 1px solid #1b2736; }
  .ckpt-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 6px 0; border-bottom: 1px solid #1d2938; font-size: 12px;
  }
  .ckpt-row:last-child { border-bottom: none; }
  .ws-meta { font-size: 11px; color: var(--muted); font-weight: 500; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .ws-sel { background: #0c121a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 2px 6px; font-size: 11px; }
  .ws-item { background: #0c121a; border: 1px solid #1b2736; border-radius: 8px; padding: 8px 10px; margin-top: 8px; }
  .ws-lbl { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--purple); margin-bottom: 3px; }
  .ws-text { font-size: 12px; line-height: 1.45; white-space: pre-wrap; word-break: break-word; color: var(--text); }
  .ws-prompt { color: var(--cyan); font-weight: 600; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  details summary { cursor: pointer; font-size: 12px; font-weight: 700; color: var(--muted); }
  pre.log {
    margin-top: 8px; background: #080c12; border: 1px solid #1b2736; border-radius: 8px;
    padding: 8px; font-size: 10.5px; line-height: 1.4; color: #b7c6d9;
    overflow-x: auto; white-space: pre; max-height: 260px;
  }
  .foot { text-align: center; font-size: 11px; color: var(--muted); margin-top: 10px; }
</style>
</head>
<body>
<header>
  <div class="title-wrap">
    <h1>BioBrain-Hybrid Loop-150M</h1>
    <div class="sub" id="subline">Loading…</div>
  </div>
  <div class="status-row">
    <div class="pill"><span class="dot" id="dot"></span><span id="state-lbl">—</span></div>
    <button class="refresh" onclick="load()">↻ <span id="cd">15</span>s</button>
  </div>
</header>

<div class="card">
  <div class="hero-top">
    <div class="big-pct" id="pct">0.00%</div>
    <span class="stage-badge" id="stage">—</span>
  </div>
  <div class="bar-bg"><div class="bar-fill" id="pbar" style="width:0%"></div></div>
  <div class="hero-meta">
    <span>Tokens: <b id="toks">—</b></span>
    <span>Step: <b id="steps">—</b></span>
    <span>Speed: <b id="tps" class="cy">—</b></span>
    <span>ETA: <b id="eta">—</b></span>
  </div>
  <div class="hero-meta" style="margin-top:5px;">
    <span>Uptime: <b id="uptime">—</b></span>
    <span>Est. finish: <b id="finish">—</b></span>
  </div>
</div>

<div class="grid">
  <div class="kpi">
    <div class="lbl"><span>FineWeb-Edu PPL</span><span class="ok">Eval</span></div>
    <div class="val ok" id="val-ppl">—</div>
    <div class="det" id="val-ppl-det">Waiting for step 2,500</div>
  </div>
  <div class="kpi">
    <div class="lbl"><span>FineMath-4+ PPL</span><span class="pu">OOD</span></div>
    <div class="val pu" id="math-ppl">—</div>
    <div class="det" id="math-ppl-det">Waiting for step 2,500</div>
  </div>
  <div class="kpi">
    <div class="lbl"><span>Loop Gain (p1→p2)</span><span class="cy">Δ</span></div>
    <div class="val cy" id="loop-gain">—</div>
    <div class="det" id="loop-det">—</div>
  </div>
  <div class="kpi">
    <div class="lbl"><span>Train NTP Loss</span><span class="am">Live</span></div>
    <div class="val" id="ntp">—</div>
    <div class="det" id="ntp-det">—</div>
  </div>
  <div class="kpi">
    <div class="lbl"><span>JEPA VICReg</span><span id="jepa-badge" class="ok">—</span></div>
    <div class="val" id="jepa-loss">—</div>
    <div class="det" id="jepa-det">—</div>
  </div>
  <div class="kpi">
    <div class="lbl"><span>PRIMAL P3_G32</span><span>3-bit</span></div>
    <div class="val" id="flip">—</div>
    <div class="det" id="primal-det">—</div>
  </div>
  <div class="kpi">
    <div class="lbl"><span>GPU Busy &amp; VRAM</span><span id="gpu-pct">—</span></div>
    <div class="val" id="vram-val">—</div>
    <div class="bar-bg" style="height:6px;margin:6px 0 3px;"><div class="bar-fill vram" id="vram-bar" style="width:0%"></div></div>
    <div class="det" id="vram-det">—</div>
  </div>
  <div class="kpi">
    <div class="lbl"><span>GPU Thermals</span><span>°C</span></div>
    <div class="val" id="temp-main">—</div>
    <div class="det" id="temp-det">—</div>
  </div>
</div>

<div class="card">
  <div class="chart-title">
    <span>Train NTP (Pass 1 vs Pass 2)</span>
    <span class="legend">
      <span><i class="sw" style="background:var(--amber)"></i>p1</span>
      <span><i class="sw" style="background:var(--cyan)"></i>p2</span>
    </span>
  </div>
  <svg class="chart" id="chart-ntp" viewBox="0 0 360 150"></svg>
</div>

<div class="card">
  <div class="chart-title">
    <span>JEPA Loss &amp; Eval PPL</span>
    <span class="legend">
      <span><i class="sw" style="background:var(--green)"></i>FW PPL</span>
      <span><i class="sw" style="background:var(--purple)"></i>Math PPL</span>
      <span><i class="sw" style="background:var(--amber)"></i>JEPA</span>
    </span>
  </div>
  <svg class="chart" id="chart-jepa" viewBox="0 0 360 150"></svg>
</div>

<div class="card">
  <div class="chart-title" style="gap:8px;flex-wrap:wrap;">
    <span>Word Salad <span style="color:var(--muted);font-weight:500;">(CPU · 0 VRAM)</span></span>
    <span class="ws-meta">
      <span id="ws-badge">Waiting…</span>
      <select id="ws-sel" class="ws-sel" style="display:none" onchange="onWsSelect()"></select>
    </span>
  </div>
  <div id="ws-body" style="font-size:12px;color:var(--muted);">No samples yet</div>
</div>

<div class="card">
  <div class="chart-title"><span>Saved Checkpoints</span><span id="ckpt-cnt" style="color:var(--muted)">0</span></div>
  <div id="ckpts" style="font-size:12px;color:var(--muted);">None yet</div>
</div>

<div class="card">
  <details>
    <summary>Recent train.log (tap to expand)</summary>
    <pre class="log mono" id="logtail">Loading…</pre>
  </details>
</div>

<div class="foot" id="foot">—</div>

<script>
let cd = 15;
let wsHistory = [];
let wsSelectedStep = null;
function fmt(n, d=2) { return (n === null || n === undefined || isNaN(n)) ? "—" : Number(n).toFixed(d); }
function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
function renderWordSalad(ws) {
  const badge = document.getElementById("ws-badge");
  const sel = document.getElementById("ws-sel");
  const body = document.getElementById("ws-body");
  wsHistory = (ws && Array.isArray(ws.history)) ? ws.history : [];
  if (ws && ws.generating) {
    badge.textContent = "Generating on CPU…";
  } else if (ws && ws.last_err && !wsHistory.length) {
    badge.textContent = "Error";
    body.textContent = ws.last_err;
    return;
  }
  if (!wsHistory.length) {
    if (!(ws && ws.generating)) badge.textContent = "Waiting for best_bf16.pt…";
    sel.style.display = "none";
    body.textContent = "Samples auto-generate on CPU whenever best_bf16.pt updates.";
    return;
  }
  const latestStep = wsHistory[0].step;
  if (wsSelectedStep === null || !wsHistory.some(h => h.step === wsSelectedStep)) {
    wsSelectedStep = latestStep;
  }
  if (wsHistory.length > 1) {
    sel.style.display = "inline-block";
    sel.innerHTML = wsHistory.map(h =>
      `<option value="${h.step}" ${h.step===wsSelectedStep?"selected":""}>step ${h.step} (${fmt(h.tokens_m,1)}M)</option>`
    ).join("");
  } else {
    sel.style.display = "none";
  }
  const snap = wsHistory.find(h => h.step === wsSelectedStep) || wsHistory[0];
  if (!(ws && ws.generating)) {
    const ppl = snap.val_p2_ppl != null ? ` · PPL ${fmt(snap.val_p2_ppl, 2)}` : "";
    badge.textContent = `step ${snap.step} · ${fmt(snap.tokens_m, 1)}M tok${ppl}`;
  }
  body.innerHTML = (snap.samples || []).map(s =>
    `<div class="ws-item"><div class="ws-lbl">${esc(s.label)}</div><div class="ws-text"><span class="ws-prompt">${esc(s.prompt)}</span>${esc(s.completion)}</div></div>`
  ).join("");
}
function onWsSelect() {
  const v = Number(document.getElementById("ws-sel").value);
  if (!isNaN(v)) {
    wsSelectedStep = v;
    renderWordSalad({generating: false, history: wsHistory});
  }
}

function drawLines(svgId, series, xKey) {
  const svg = document.getElementById(svgId);
  const W = 360, H = 150, padL = 36, padR = 10, padT = 12, padB = 22;
  const active = series.filter(s => s.pts && s.pts.length >= 2);
  if (!active.length) {
    svg.innerHTML = `<text x="180" y="78" text-anchor="middle" fill="#64748b" font-size="11">Collecting more points…</text>`;
    return;
  }
  const xs = active.flatMap(s => s.pts.map(p => p.x));
  const ys = active.flatMap(s => s.pts.map(p => p.y));
  const xmin = Math.min(...xs), xmax = Math.max(...xs) || 1;
  let ymin = Math.min(...ys), ymax = Math.max(...ys);
  if (ymax - ymin < 1e-4) { ymin -= 0.1; ymax += 0.1; }
  const ypad = (ymax - ymin) * 0.08;
  ymin -= ypad; ymax += ypad;
  const sx = x => padL + ((x - xmin) / Math.max(1e-6, xmax - xmin)) * (W - padL - padR);
  const sy = y => H - padB - ((y - ymin) / Math.max(1e-6, ymax - ymin)) * (H - padT - padB);

  let html = "";
  for (let i = 0; i <= 3; i++) {
    const gy = padT + (i / 3) * (H - padT - padB);
    const val = ymax - (i / 3) * (ymax - ymin);
    html += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W-padR}" y2="${gy.toFixed(1)}" stroke="#1b2736" stroke-width="1"/>`;
    html += `<text x="${padL-4}" y="${(gy+3).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="9">${val >= 100 ? val.toFixed(0) : val.toFixed(2)}</text>`;
  }
  html += `<text x="${padL}" y="${H-6}" fill="#64748b" font-size="9">${xmin.toFixed(0)}M</text>`;
  html += `<text x="${W-padR}" y="${H-6}" text-anchor="end" fill="#64748b" font-size="9">${xmax.toFixed(0)}M tok</text>`;

  for (const s of active) {
    const d = s.pts.map((p, i) => `${i===0?"M":"L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width||2}" ${s.dash?`stroke-dasharray="${s.dash}"`:""} stroke-linejoin="round" stroke-linecap="round"/>`;
  }
  svg.innerHTML = html;
}

async function load() {
  try {
    const r = await fetch("/api/status", {cache: "no-store", headers: {"X-Pinggy-No-Screen": "1", "Bypass-Tunnel-Reminder": "true"}});
    const d = await r.json();
    const alive = d.proc && d.proc.alive;
    document.getElementById("dot").className = "dot" + (alive ? "" : " off");
    document.getElementById("state-lbl").textContent = alive ? "RUNNING" : "STOPPED";
    document.getElementById("subline").textContent = `${d.params_m}M · 24 eff. layers · ${d.kv_kb_tok} KB/tok KV · PID ${d.proc.pid || "—"}`;

    document.getElementById("pct").textContent = `${fmt(d.pct_done, 2)}%`;
    document.getElementById("pbar").style.width = `${Math.min(100, Math.max(0, d.pct_done))}%`;
    document.getElementById("uptime").textContent = d.proc.elapsed || "—";
    document.getElementById("finish").textContent = d.finish_local || "—";

    const lt = d.latest;
    if (lt) {
      document.getElementById("stage").textContent = lt.stage;
      document.getElementById("toks").textContent = `${(lt.tokens_m / 1000).toFixed(3)}B / ${d.target_tokens_b}B`;
      document.getElementById("steps").textContent = `${lt.step.toLocaleString()} / ${d.target_steps.toLocaleString()}`;
      document.getElementById("tps").textContent = `${lt.tok_s.toLocaleString()} tok/s`;
      document.getElementById("eta").textContent = `${fmt(lt.eta_h, 1)}h (${fmt(lt.eta_h/24, 2)}d)`;
      document.getElementById("ntp").textContent = fmt(lt.ntp, 3);
      document.getElementById("ntp-det").textContent = `p1 ${fmt(lt.p1, 3)} → p2 ${fmt(lt.p2, 3)}`;
      document.getElementById("jepa-loss").textContent = fmt(lt.jepa, 3);
      document.getElementById("flip").textContent = `${fmt(lt.flip_pct, 2)}%`;
      document.getElementById("primal-det").textContent = `vg ${fmt(lt.vg, 2)} · lr ${lt.lr.toExponential(2)}` + (d.rails_last ? ` · rails ${(d.rails_last.rebalanced/1e6).toFixed(2)}M` : "");
    }

    const le = d.latest_eval, be = d.best_eval;
    if (le) {
      document.getElementById("val-ppl").textContent = fmt(le.val_p2_ppl, 2);
      document.getElementById("val-ppl-det").textContent = `Best ${fmt(be.val_p2_ppl, 2)} @ step ${be.step.toLocaleString()}`;
      document.getElementById("math-ppl").textContent = fmt(le.math_p2_ppl, 2);
      document.getElementById("math-ppl-det").textContent = `Δ ${le.math_loop_gain >= 0 ? "+" : ""}${fmt(le.math_loop_gain, 4)} (p1→p2)`;
      document.getElementById("loop-gain").textContent = `${le.val_loop_gain >= 0 ? "+" : ""}${fmt(le.val_loop_gain, 4)}`;
      document.getElementById("loop-det").textContent = `Eval p1 ${fmt(le.val_p1_loss, 3)} → p2 ${fmt(le.val_p2_loss, 3)}`;
      document.getElementById("jepa-det").textContent = `λ ${lt ? fmt(lt.lam, 4) : "—"} · rank ${fmt(le.eff_rank, 1)} · cos ${fmt(le.cos_offdiag, 3)}`;
    } else if (lt) {
      const dg = lt.p1 - lt.p2;
      document.getElementById("loop-gain").textContent = `${dg >= 0 ? "+" : ""}${fmt(dg, 3)}`;
      document.getElementById("loop-det").textContent = "Live train gap (eval @ 2,500)";
      document.getElementById("jepa-det").textContent = `λ ${fmt(lt.lam, 4)} · eval pending`;
    }
    const jb = document.getElementById("jepa-badge");
    jb.textContent = d.jepa_status;
    jb.className = d.jepa_status === "WATCH" ? "am" : "ok";

    const g = d.gpu;
    document.getElementById("gpu-pct").textContent = g.gpu_busy_pct != null ? `${g.gpu_busy_pct.toFixed(0)}%` : "—";
    if (g.vram_used_gb != null && g.vram_total_gb != null) {
      const vp = (g.vram_used_gb / g.vram_total_gb) * 100;
      document.getElementById("vram-val").textContent = `${fmt(g.vram_used_gb, 2)} GB`;
      document.getElementById("vram-bar").style.width = `${Math.min(100, vp)}%`;
      document.getElementById("vram-det").textContent = `of ${fmt(g.vram_total_gb, 1)} GB total` + (lt ? ` (${(lt.vram_alloc_mb/1024).toFixed(2)} GB torch)` : "");
    }
    if (g.temp_junction_c != null) {
      document.getElementById("temp-main").textContent = `${g.temp_junction_c.toFixed(0)}°C`;
      document.getElementById("temp-main").className = "val " + (g.temp_junction_c >= 88 ? "rd" : g.temp_junction_c >= 78 ? "am" : "ok");
      document.getElementById("temp-det").textContent = `Edge ${fmt(g.temp_edge_c,0)}° · Junc ${fmt(g.temp_junction_c,0)}° · Mem ${fmt(g.temp_mem_c,0)}°`;
    }

    const cs = d.chart_steps || [];
    drawLines("chart-ntp", [
      { color: "#fbbf24", dash: "4,3", width: 1.6, pts: cs.map(p => ({x: p.tokens_m, y: p.p1})) },
      { color: "#38bdf8", width: 2.2, pts: cs.map(p => ({x: p.tokens_m, y: p.p2})) },
    ]);

    const evs = d.evals || [];
    if (evs.length >= 2) {
      drawLines("chart-jepa", [
        { color: "#34d399", width: 2.2, pts: evs.map(e => ({x: e.tokens/1e6, y: e.val_p2_ppl})) },
        { color: "#a78bfa", width: 2.0, pts: evs.map(e => ({x: e.tokens/1e6, y: e.math_p2_ppl})) },
      ]);
    } else {
      drawLines("chart-jepa", [
        { color: "#fbbf24", width: 2.0, pts: cs.filter(p => p.jepa > 0).map(p => ({x: p.tokens_m, y: p.jepa})) },
      ]);
    }

    renderWordSalad(d.word_salad);

    const ck = d.checkpoints || [];
    document.getElementById("ckpt-cnt").textContent = ck.length;
    document.getElementById("ckpts").innerHTML = ck.length
      ? ck.map(c => `<div class="ckpt-row"><span class="mono">${c.name}</span><span style="color:var(--muted)">${c.size_mb} MB · ${c.updated}</span></div>`).join("")
      : "None yet";

    document.getElementById("logtail").textContent = (d.log_tail || []).join("\n");
    document.getElementById("foot").textContent = `Updated ${d.server_time} · 0 MB GPU VRAM · Auto-refresh 15s`;
    cd = 15;
  } catch (e) {
    document.getElementById("state-lbl").textContent = "OFFLINE";
    document.getElementById("dot").className = "dot off";
  }
}

setInterval(() => {
  cd--;
  if (cd <= 0) load();
  else document.getElementById("cd").textContent = cd;
}, 1000);
load();
</script>
</body>
</html>
"""


def make_handler(run_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            accept = self.headers.get("Accept-Encoding", "")
            use_gzip = "gzip" in accept and len(body) > 512
            if use_gzip:
                body = gzip.compress(body, compresslevel=6)
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/status":
                payload = json.dumps(build_status(run_dir)).encode("utf-8")
                self._send(200, payload, "application/json; charset=utf-8")
            elif path in ("/", "/index.html"):
                self._send(200, DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/health":
                self._send(200, b'{"ok":true}', "application/json")
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=4195)
    p.add_argument("--run-dir", default="/data/biobrain_lm/runs/loop_150m_3b")
    args = p.parse_args()

    os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
    run_dir = Path(args.run_dir)
    threading.Thread(target=_word_salad_watcher, args=(run_dir,), daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(run_dir))
    print(f"[Dashboard] Serving {run_dir} at http://{args.host}:{args.port} (0 MB VRAM)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
