#!/usr/bin/env python3
"""Zero-VRAM CPU word-salad snapshot generator for BioBrain-Hybrid live runs."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from transformers import AutoTokenizer

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM

PROMPTS = [
    ("General", "The history of the Roman Empire began when"),
    ("Science", "Photosynthesis is the process by which"),
    ("Math", "To solve the equation 2x + 6 = 14, first"),
    ("Python", 'def fibonacci(n):\n    """Return the nth Fibonacci number."""\n'),
]


def _best_eval_record(metrics_path: Path) -> Dict[str, Any]:
    best: Optional[Dict[str, Any]] = None
    if not metrics_path.exists():
        return {}
    try:
        for line in metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ppl = rec.get("val_p2_ppl")
            if ppl is None:
                continue
            if best is None or float(ppl) < float(best["val_p2_ppl"]):
                best = rec
    except OSError:
        return {}
    return best or {}


def _load_tokenizer(name: str):
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(name, local_files_only=False)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate CPU word-salad samples from best_bf16.pt")
    p.add_argument("--run-dir", type=str, default="/data/biobrain_lm/runs/loop_150m_3b")
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--rep-penalty", type=float, default=1.1)
    p.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    args = p.parse_args()

    torch.set_num_threads(6)
    run_dir = Path(args.run_dir)
    cfg_path = run_dir / "config.json"
    ckpt_path = run_dir / "best_bf16.pt"
    out_path = run_dir / "word_salad.json"

    if not cfg_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"Missing config.json or best_bf16.pt in {run_dir}")

    t0 = time.perf_counter()
    ckpt_mtime = round(ckpt_path.stat().st_mtime, 3)
    best_ev = _best_eval_record(run_dir / "metrics.jsonl")

    cfg = BioHybridConfig.from_json(cfg_path)
    model = BioHybridForCausalLM(cfg).float().eval()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    tok = _load_tokenizer(args.tokenizer)
    eos_id = int(tok.eos_token_id or 0)

    samples: List[Dict[str, str]] = []
    with torch.no_grad():
        for label, prompt in PROMPTS:
            torch.manual_seed(42)
            ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], dtype=torch.long)
            out_ids = model.generate(
                ids,
                max_new_tokens=args.max_new,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.rep_penalty,
                eos_token_id=eos_id,
                use_cache=True,
            )
            completion = tok.decode(out_ids[0, ids.shape[1] :].tolist(), skip_special_tokens=True)
            samples.append({"label": label, "prompt": prompt, "completion": completion})

    gen_sec = round(time.perf_counter() - t0, 2)
    step = int(best_ev["step"]) if "step" in best_ev else 0
    tokens_m = round(float(best_ev.get("tokens", 0)) / 1e6, 1)
    snapshot: Dict[str, Any] = {
        "step": step,
        "tokens_m": tokens_m,
        "val_p2_ppl": best_ev.get("val_p2_ppl"),
        "math_p2_ppl": best_ev.get("math_p2_ppl"),
        "ckpt_mtime": ckpt_mtime,
        "generated_at": datetime.datetime.now().strftime("%b %d, %I:%M %p"),
        "gen_sec": gen_sec,
        "samples": samples,
    }

    history: List[Dict[str, Any]] = []
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("history"), list):
                history = [h for h in prev["history"] if int(h.get("step", -1)) != step]
        except Exception:
            history = []
    history.append(snapshot)
    history.sort(key=lambda x: (int(x.get("step", 0)), float(x.get("ckpt_mtime", 0.0))), reverse=True)
    history = history[:12]

    payload = {"latest": history[0], "history": history}
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    print(f"[WordSalad] step={step} ({tokens_m}M tok) | ppl={snapshot['val_p2_ppl']} | gen={gen_sec}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
