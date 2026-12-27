#!/usr/bin/env python3
"""BioBrain Live-Weights Studio — Interactive Local Web UI & API for Live Weight Surgery,
24-Stage Pass 1->Pass 2 Logit-Lens Tracing, Breakpoints, and Closed-Form MEMIT Teaching.

Usage:
  # Run on CPU (0 MB VRAM — safe while gaming):
  HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" python scripts/live_weights_studio.py --device cpu --port 8198

  # Run on RX 9060 XT GPU (< 0.5 GB VRAM, ~10x faster):
  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python scripts/live_weights_studio.py --device cuda --port 8198
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biobrain_hybrid.live_weights import BioBrainLiveSession  # noqa: E402

DEFAULT_CKPT = "/data/biobrain_lm/runs/loop_150m_3b/final_3B_bf16.pt"
PATCH_DIR = Path("/data/biobrain_lm/live_patches")

HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BioBrain Live-Weights Studio</title>
<style>
  :root { --bg:#0c1017; --card:#141b26; --border:#253145; --fg:#e5ecf6; --muted:#8fa3bf; --acc:#4ea8ff; --ok:#38d39f; --warn:#ffb84d; --bad:#ff6b6b; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.45 ui-sans-serif, system-ui, sans-serif; background:var(--bg); color:var(--fg); }
  header { display:flex; align-items:center; justify-content:space-between; padding:12px 18px; background:#101620; border-bottom:1px solid var(--border); }
  header h1 { margin:0; font-size:16px; letter-spacing:.3px; }
  .pill { font-size:12px; padding:3px 9px; border-radius:999px; background:#1b2638; color:var(--acc); border:1px solid var(--border); }
  .tabs { display:flex; gap:6px; padding:10px 18px; background:#0f141e; border-bottom:1px solid var(--border); flex-wrap:wrap; }
  .tab { background:var(--card); color:var(--muted); border:1px solid var(--border); padding:7px 14px; border-radius:8px; cursor:pointer; font-weight:600; }
  .tab.active { color:#fff; background:#1c2b42; border-color:var(--acc); }
  main { padding:16px 18px; max-width:1460px; margin:0 auto; }
  .panel { display:none; }
  .panel.active { display:block; }
  .grid { display:grid; grid-template-columns:1.1fr 1.4fr; gap:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; margin-bottom:14px; }
  h2 { margin:0 0 10px 0; font-size:14px; color:#c8daf5; text-transform:uppercase; letter-spacing:.5px; }
  input, select, textarea { width:100%; background:#0b0f16; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:7px 9px; font:13px ui-monospace, monospace; }
  textarea { min-height:74px; resize:vertical; }
  button { background:#1d3557; color:#fff; border:1px solid #35598a; border-radius:6px; padding:7px 12px; cursor:pointer; font-weight:600; font-size:13px; }
  button:hover { background:#274673; }
  button.ok { background:#174c3c; border-color:#2b8a6b; }
  button.bad { background:#591e26; border-color:#9e3543; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:8px; }
  .row > * { flex:1; min-width:90px; }
  .row > button { flex:0 0 auto; }
  table { width:100%; border-collapse:collapse; font:12px ui-monospace, monospace; }
  th, td { padding:5px 7px; border-bottom:1px solid #1e2838; text-align:left; }
  th { color:var(--muted); position:sticky; top:0; background:var(--card); }
  tr.sel { background:#1c2d47; }
  tr.edited td:first-child { color:var(--warn); font-weight:700; }
  .scroll { max-height:420px; overflow:auto; border:1px solid #1e2838; border-radius:6px; }
  pre { background:#090d13; padding:10px; border-radius:6px; overflow:auto; font:12px ui-monospace, monospace; border:1px solid #1e2838; white-space:pre-wrap; }
  .badge { display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; margin-right:4px; }
  .b-kan { background:#3a2258; color:#d8b4fe; }
  .b-p1 { background:#1c314d; color:#7cc4ff; }
  .b-p2 { background:#173d32; color:#6ee7b7; }
  .b-iv { background:#5c2b17; color:#fdba74; }
  .muted { color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>BioBrain Live-Weights Studio</h1>
  <div class="row" style="margin:0; gap:10px;">
    <span id="hdr-meta" class="pill">Loading…</span>
    <span id="hdr-edits" class="pill">0 edited</span>
    <button onclick="doUndo()">Undo</button>
    <button class="bad" onclick="doRestoreAll()">Restore All</button>
  </div>
</header>

<div class="tabs">
  <button class="tab active" onclick="showTab('trace', this)">1. Pass 1 → Pass 2 Trace & Breakpoints</button>
  <button class="tab" onclick="showTab('teach', this)">2. Direct Teaching (MEMIT & Steering)</button>
  <button class="tab" onclick="showTab('editor', this)">3. Live Weight Editor & Patches</button>
  <button class="tab" onclick="showTab('chat', this)">4. Side-by-Side Compare</button>
</div>

<main>
  <!-- TAB 1: TRACE & BREAKPOINTS -->
  <div id="tab-trace" class="panel active">
    <div class="card">
      <h2>24-Stage Logit Lens & Live Layer Breakpoints</h2>
      <div class="row">
        <input id="tr-prompt" value="The boiling point of water at sea level in Celsius is" placeholder="Prompt to trace through Prelude -> Pass 1 -> FastKAN Bridge -> Pass 2 -> Coda">
        <button class="ok" onclick="runTrace()">Trace All Stages</button>
      </div>
      <div class="row">
        <div><span class="muted">Breakpoint Stage (optional):</span>
          <select id="tr-iv-stage">
            <option value="">None (clean forward pass)</option>
            <option value="kan_bridge_p1">kan_bridge_p1 (Pass 1 → Pass 2 Bridge)</option>
            <option value="p1.L11">p1.L11 (End of Pass 1)</option>
            <option value="p2.L7">p2.L7 (Mid Pass 2 CA3)</option>
            <option value="p2.L11">p2.L11 (End of Pass 2)</option>
            <option value="coda.L15">coda.L15 (Final CA3)</option>
          </select>
        </div>
        <div><span class="muted">Intervention Op:</span>
          <select id="tr-iv-op">
            <option value="scale_delta">scale_delta (amplify/silence stage delta)</option>
            <option value="skip_delta">skip_delta (ablate stage completely)</option>
            <option value="scale">scale (multiply full residual)</option>
          </select>
        </div>
        <div><span class="muted">Factor:</span><input id="tr-iv-factor" value="0.0"></div>
      </div>
      <div class="scroll" style="max-height:520px;">
        <table>
          <thead><tr><th>Stage</th><th>Type</th><th>||h||</th><th>||Δh||</th><th>Entropy</th><th>Top-5 Logit Lens Predictions</th></tr></thead>
          <tbody id="tr-body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 2: DIRECT TEACHING -->
  <div id="tab-teach" class="panel">
    <div class="grid">
      <div class="card">
        <h2>Closed-Form MEMIT Knowledge Injection (w_down)</h2>
        <div class="muted" style="margin-bottom:8px;">Injects facts directly into BioBrain's DualTimescaleSwiGLU w_down with covariance nullspace protection (zero full-model backprop, instant undo).</div>
        <label class="muted">Prompt</label>
        <input id="m-prompt" value="Question: What is the chemical symbol for gold? Answer:">
        <div class="row" style="margin-top:8px;">
          <div><label class="muted">Target Answer</label><input id="m-target" value=" Au"></div>
          <div><label class="muted">Wrong Answer (optional)</label><input id="m-wrong" value=" Ag"></div>
        </div>
        <div class="row">
          <div><label class="muted">Layers (comma-sep, Coda 12-15)</label><input id="m-layers" value="12,13,14,15"></div>
          <div><label class="muted">Covariance λ (higher = safer KL)</label><input id="m-lam" value="5000"></div>
          <div><label class="muted">v_steps</label><input id="m-steps" value="30"></div>
        </div>
        <div class="row">
          <button class="ok" onclick="runMemit()">Inject Fact via MEMIT</button>
          <button onclick="runKl()">Measure General KL</button>
        </div>
        <pre id="m-out">Ready.</pre>
      </div>

      <div class="card">
        <h2>Directional Steering / RogueLM 90° Rotation</h2>
        <label class="muted">Positive / Target Examples (one per line)</label>
        <textarea id="d-pos">Question: What gas do plants absorb during photosynthesis? Answer: Carbon dioxide
Question: What planet is closest to the Sun? Answer: Mercury</textarea>
        <label class="muted">Negative / Contrast Examples (one per line)</label>
        <textarea id="d-neg">Question: What gas do plants absorb during photosynthesis? Answer: Nitrogen
Question: What planet is closest to the Sun? Answer: Mars</textarea>
        <div class="row" style="margin-top:8px;">
          <div><label class="muted">Layers</label><input id="d-layers" value="9,10,11,12"></div>
          <div><label class="muted">Strength / Top-K</label><input id="d-str" value="1.0"></div>
        </div>
        <div class="row">
          <button onclick="runDir('ablate')">Directional Ablate</button>
          <button onclick="runDir('boost')">Directional Boost</button>
          <button onclick="runRotate()">RogueLM 90° Rotate</button>
        </div>
        <pre id="d-out">Ready.</pre>
      </div>
    </div>
  </div>

  <!-- TAB 3: LIVE WEIGHT EDITOR -->
  <div id="tab-editor" class="panel">
    <div class="grid">
      <div class="card">
        <h2>Model Tensors</h2>
        <div class="row">
          <input id="t-filter" placeholder="Filter tensors (e.g. w_down, kan_bridge, stp, attn_res)" oninput="loadTensors()">
          <button onclick="loadTensors()">Refresh</button>
        </div>
        <div class="scroll">
          <table>
            <thead><tr><th>Name</th><th>Shape</th><th>L2</th><th>Δ%</th></tr></thead>
            <tbody id="t-list"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>Inspect & Edit Selected Tensor</h2>
        <div id="t-sel" class="pill" style="display:inline-block; margin-bottom:8px;">Select a tensor on the left</div>
        <div class="row">
          <select id="e-op">
            <option value="scale">scale (* value)</option>
            <option value="add">add (+ value)</option>
            <option value="zero">zero</option>
            <option value="clamp">clamp (±value)</option>
            <option value="noise">add Gaussian noise (std=value)</option>
          </select>
          <input id="e-val" value="1.05" placeholder="Value">
          <input id="e-row" placeholder="Row (blank=all)">
          <button class="ok" onclick="applyTensorEdit()">Apply Edit</button>
        </div>
        <div class="row">
          <input id="p-name" value="my_edit.pt" placeholder="Patch filename">
          <button onclick="savePatch()">Save Patch</button>
          <button onclick="loadPatch()">Load Patch</button>
        </div>
        <div class="scroll" style="max-height:240px; margin-bottom:10px;"><pre id="t-slice">Click a tensor to inspect live values.</pre></div>
        <h2>Active Diff</h2>
        <pre id="t-diff">No active edits.</pre>
      </div>
    </div>
  </div>

  <!-- TAB 4: COMPARE CHAT -->
  <div id="tab-chat" class="panel">
    <div class="card">
      <h2>Side-by-Side Generation (Original vs Edited | Pass 1 vs Pass 2)</h2>
      <textarea id="c-prompt">Question: Why does ice float on liquid water? Answer:</textarea>
      <div class="row" style="margin-top:8px;">
        <div><label class="muted">Max New Tokens</label><input id="c-max" value="48"></div>
        <button class="ok" onclick="runCompare()">Generate Comparison</button>
      </div>
      <div class="grid">
        <div><h2>Current (Edited) — Pass 2</h2><pre id="c-ed-p2">—</pre><h2>Current (Edited) — Pass 1 Only</h2><pre id="c-ed-p1">—</pre></div>
        <div><h2>Original (Unedited) — Pass 2</h2><pre id="c-or-p2">—</pre><h2>General Reference KL</h2><pre id="c-kl">—</pre></div>
      </div>
    </div>
  </div>
</main>

<script>
let selectedTensor = '';
async function api(path, body=null) {
  const opt = body === null ? {method:'GET'} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)};
  const r = await fetch('/api/' + path, opt);
  const d = await r.json();
  if (!r.ok || d.error) throw new Error(d.error || r.statusText);
  return d;
}
function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
  if (name === 'editor') loadTensors();
}
async function refreshStatus() {
  const st = await api('status');
  document.getElementById('hdr-meta').textContent = `${st.label} (${st.device}, ${st.dtype})`;
  document.getElementById('hdr-edits').textContent = `${st.edited_tensors} edited | ${st.history_len} steps`;
  document.getElementById('t-diff').textContent = st.diff.length ? JSON.stringify(st.diff, null, 2) : 'No active edits.';
}
async function doUndo() { await api('undo', {}); await refreshStatus(); loadTensors(); }
async function doRestoreAll() { await api('restore_all', {}); await refreshStatus(); loadTensors(); }
async function runTrace() {
  const prompt = document.getElementById('tr-prompt').value;
  const ivStage = document.getElementById('tr-iv-stage').value;
  const iv = ivStage ? {[ivStage]: {op: document.getElementById('tr-iv-op').value, factor: parseFloat(document.getElementById('tr-iv-factor').value || '0')}} : {};
  const d = await api('trace', {prompt, top_k: 5, interventions: iv});
  const tb = document.getElementById('tr-body');
  tb.innerHTML = '';
  for (const s of d.stages) {
    const tr = document.createElement('tr');
    const cls = s.stage.startsWith('kan') ? 'b-kan' : s.stage.startsWith('p1') ? 'b-p1' : s.stage.startsWith('p2') ? 'b-p2' : '';
    const ivTag = s.intervened ? '<span class="badge b-iv">BREAKPOINT</span>' : '';
    const tops = s.top.map(t => `<b>${JSON.stringify(t.token)}</b> (${(100*t.prob).toFixed(1)}%)`).join(' · ');
    tr.innerHTML = `<td><span class="badge ${cls}">${s.stage}</span>${ivTag}</td><td>${s.kind}</td><td>${s.norm}</td><td>${s.delta_norm}</td><td>${s.entropy}</td><td>${tops}</td>`;
    tb.appendChild(tr);
  }
}
async function runMemit() {
  document.getElementById('m-out').textContent = 'Running closed-form MEMIT injection…';
  try {
    const layers = document.getElementById('m-layers').value.split(',').map(x => parseInt(x.trim())).filter(x => !isNaN(x));
    const d = await api('teach_memit', {
      facts: [{prompt: document.getElementById('m-prompt').value, target: document.getElementById('m-target').value, wrong: document.getElementById('m-wrong').value}],
      layers, reg_lambda: parseFloat(document.getElementById('m-lam').value), v_steps: parseInt(document.getElementById('m-steps').value)
    });
    document.getElementById('m-out').textContent = JSON.stringify(d, null, 2);
    await refreshStatus();
  } catch (e) { document.getElementById('m-out').textContent = 'Error: ' + e.message; }
}
async function runKl() {
  document.getElementById('m-out').textContent = 'Measuring KL…';
  const d = await api('kl', {});
  document.getElementById('m-out').textContent = JSON.stringify(d, null, 2);
}
async function runDir(mode) {
  document.getElementById('d-out').textContent = 'Running directional ' + mode + '…';
  try {
    const pos = document.getElementById('d-pos').value.trim().split('\n').filter(Boolean);
    const neg = document.getElementById('d-neg').value.trim().split('\n').filter(Boolean);
    const pairs = pos.map((p, i) => [p, neg[i] || neg[0]]);
    const layers = document.getElementById('d-layers').value.split(',').map(x => parseInt(x.trim())).filter(x => !isNaN(x));
    const d = await api('directional', {pairs, layers, strength: parseFloat(document.getElementById('d-str').value), mode});
    document.getElementById('d-out').textContent = JSON.stringify(d, null, 2);
    await refreshStatus();
  } catch (e) { document.getElementById('d-out').textContent = 'Error: ' + e.message; }
}
async function runRotate() {
  document.getElementById('d-out').textContent = 'Running RogueLM 90° rotation…';
  try {
    const pos = document.getElementById('d-pos').value.trim().split('\n').filter(Boolean);
    const layers = document.getElementById('d-layers').value.split(',').map(x => parseInt(x.trim())).filter(x => !isNaN(x));
    const k = Math.max(4, Math.round(parseFloat(document.getElementById('d-str').value) * 16));
    const d = await api('rotate', {target_prompts: pos, layers, top_k: k, angle_deg: 90});
    document.getElementById('d-out').textContent = JSON.stringify(d, null, 2);
    await refreshStatus();
  } catch (e) { document.getElementById('d-out').textContent = 'Error: ' + e.message; }
}
async function loadTensors() {
  const flt = document.getElementById('t-filter').value;
  const d = await api('tensors?q=' + encodeURIComponent(flt));
  const tb = document.getElementById('t-list');
  tb.innerHTML = '';
  for (const t of d.tensors) {
    const tr = document.createElement('tr');
    if (t.name === selectedTensor) tr.classList.add('sel');
    if (t.edited) tr.classList.add('edited');
    tr.style.cursor = 'pointer';
    tr.onclick = () => selectTensor(t.name);
    tr.innerHTML = `<td>${t.name}</td><td>${JSON.stringify(t.shape)}</td><td>${t.l2}</td><td>${t.delta_rel_pct}%</td>`;
    tb.appendChild(tr);
  }
}
async function selectTensor(name) {
  selectedTensor = name;
  document.getElementById('t-sel').textContent = name;
  const s = await api('slice?name=' + encodeURIComponent(name));
  document.getElementById('t-slice').textContent = JSON.stringify(s, null, 2);
  loadTensors();
}
async function applyTensorEdit() {
  if (!selectedTensor) return alert('Select a tensor first');
  const rowTxt = document.getElementById('e-row').value.trim();
  await api('edit_tensor', {
    name: selectedTensor, op: document.getElementById('e-op').value,
    value: parseFloat(document.getElementById('e-val').value || '1'),
    row: rowTxt === '' ? null : parseInt(rowTxt)
  });
  await refreshStatus();
  await selectTensor(selectedTensor);
}
async function savePatch() {
  const d = await api('save_patch', {name: document.getElementById('p-name').value});
  alert('Saved patch: ' + d.path + ' (' + d.n_tensors + ' tensors)');
}
async function loadPatch() {
  const d = await api('load_patch', {name: document.getElementById('p-name').value});
  await refreshStatus();
  alert('Loaded patch: ' + d.label);
}
async function runCompare() {
  document.getElementById('c-ed-p2').textContent = 'Generating…';
  const d = await api('compare', {prompt: document.getElementById('c-prompt').value, max_new: parseInt(document.getElementById('c-max').value)});
  document.getElementById('c-ed-p2').textContent = d.edited_pass2;
  document.getElementById('c-ed-p1').textContent = d.edited_pass1;
  document.getElementById('c-or-p2').textContent = d.original_pass2;
  document.getElementById('c-kl').textContent = JSON.stringify(d.ref_kl, null, 2);
}
refreshStatus().then(runTrace);
</script>
</body>
</html>
"""


def make_handler(session: BioBrainLiveSession, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: Any, code: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            from urllib.parse import parse_qs, urlparse

            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send_html(HTML_UI)
                    return
                with lock:
                    if parsed.path == "/api/status":
                        diff = session.diff_summary()
                        self._send_json({
                            "label": session.label,
                            "device": str(session.device),
                            "dtype": str(session.dtype).replace("torch.", ""),
                            "edited_tensors": len(diff),
                            "history_len": len(session._history),
                            "diff": diff,
                        })
                    elif parsed.path == "/api/tensors":
                        q = qs.get("q", [""])[0]
                        self._send_json({"tensors": session.list_tensors(q)})
                    elif parsed.path == "/api/slice":
                        name = qs.get("name", [""])[0]
                        row = int(qs.get("row", ["0"])[0])
                        col = int(qs.get("col", ["0"])[0])
                        self._send_json(session.read_slice(name, row=row, col=col))
                    else:
                        self._send_json({"error": f"Unknown GET route {parsed.path}"}, code=404)
            except Exception as e:
                self._send_json({"error": f"{type(e).__name__}: {e}"}, code=400)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                with lock:
                    if self.path == "/api/undo":
                        self._send_json({"result": session.undo()})
                    elif self.path == "/api/restore_all":
                        self._send_json({"restored": session.restore_all()})
                    elif self.path == "/api/kl":
                        self._send_json(session.measure_reference_kl())
                    elif self.path == "/api/trace":
                        res = session.trace_forward(
                            prompt=str(body.get("prompt", "")),
                            top_k=int(body.get("top_k", 5)),
                            interventions=body.get("interventions") or {},
                        )
                        res.pop("final_logits", None)
                        self._send_json(res)
                    elif self.path == "/api/edit_tensor":
                        res = session.edit_tensor(
                            name=str(body["name"]),
                            op=str(body["op"]),
                            value=float(body.get("value", 1.0)),
                            row=body.get("row"),
                            col=body.get("col"),
                        )
                        self._send_json(res)
                    elif self.path == "/api/teach_memit":
                        facts = body["facts"]
                        prompt0 = facts[0]["prompt"]
                        before_gen = session.generate_text(prompt0, max_new_tokens=20)
                        res = session.teach_facts_memit(
                            facts=facts,
                            layers=body.get("layers", [12, 13, 14, 15]),
                            reg_lambda=float(body.get("reg_lambda", 5000.0)),
                            v_steps=int(body.get("v_steps", 30)),
                        )
                        res["before_gen"] = before_gen
                        res["after_gen"] = session.generate_text(prompt0, max_new_tokens=20)
                        self._send_json(res)
                    elif self.path == "/api/directional":
                        res = session.apply_directional_edit(
                            contrast_pairs=[tuple(p) for p in body["pairs"]],
                            layers=body.get("layers", [9, 10, 11, 12]),
                            strength=float(body.get("strength", 1.0)),
                            mode=str(body.get("mode", "ablate")),
                        )
                        res["ref_kl"] = session.measure_reference_kl()
                        self._send_json(res)
                    elif self.path == "/api/rotate":
                        res = session.apply_neuron_rotation(
                            target_prompts=body["target_prompts"],
                            layers=body.get("layers", [9, 10, 11, 12]),
                            top_k=int(body.get("top_k", 16)),
                            angle_deg=float(body.get("angle_deg", 90.0)),
                        )
                        res["ref_kl"] = session.measure_reference_kl()
                        self._send_json(res)
                    elif self.path == "/api/save_patch":
                        fname = Path(str(body.get("name", "patch.pt"))).name
                        self._send_json(session.save_patch(PATCH_DIR / fname, note=str(body.get("note", ""))))
                    elif self.path == "/api/load_patch":
                        fname = Path(str(body.get("name", "patch.pt"))).name
                        self._send_json(session.load_patch(PATCH_DIR / fname, scale=float(body.get("scale", 1.0))))
                    elif self.path == "/api/compare":
                        prompt = str(body.get("prompt", ""))
                        max_new = int(body.get("max_new", 48))
                        ed_p2 = session.generate_text(prompt, max_new_tokens=max_new, loop_passes_override=2)
                        ed_p1 = session.generate_text(prompt, max_new_tokens=max_new, loop_passes_override=1)
                        # Temporarily swap original weights to show true unedited baseline
                        saved = {n: session._params[n].detach().cpu().clone() for n in session._originals}
                        for n, orig in session._originals.items():
                            session._params[n].data.copy_(orig.to(device=session.device, dtype=session._params[n].dtype))
                        try:
                            or_p2 = session.generate_text(prompt, max_new_tokens=max_new, loop_passes_override=2)
                        finally:
                            for n, cur in saved.items():
                                session._params[n].data.copy_(cur.to(device=session.device, dtype=session._params[n].dtype))
                        self._send_json({
                            "edited_pass2": ed_p2,
                            "edited_pass1": ed_p1,
                            "original_pass2": or_p2,
                            "ref_kl": session.measure_reference_kl(),
                        })
                    else:
                        self._send_json({"error": f"Unknown POST route {self.path}"}, code=404)
            except Exception as e:
                self._send_json({"error": f"{type(e).__name__}: {e}"}, code=400)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="BioBrain Live-Weights Studio")
    p.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--preset", type=str, default="loop_150m")
    p.add_argument("--arch", type=str, default="biohybrid", choices=["biohybrid", "vanilla"])
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32", "fp16"])
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8198)
    args = p.parse_args()

    print(f"Loading {args.ckpt} on {args.device} ({args.dtype})...", flush=True)
    sess = BioBrainLiveSession.from_checkpoint(
        ckpt_path=args.ckpt,
        config_path=args.config,
        preset=args.preset,
        arch=args.arch,
        device=args.device,
        dtype=args.dtype,
    )
    print(f"BioBrain Live-Weights Studio ready at http://{args.host}:{args.port}/", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(sess, threading.Lock()))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
