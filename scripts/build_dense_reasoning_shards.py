#!/usr/bin/env python3
"""Build high-density STEM/reasoning and code uint16 token shards on /data using HF streaming.

Tokenizer: HuggingFaceTB/SmolLM2-135M (vocab_size=49152, eos_token_id=0) — exact match to
existing tokenized shards in /data/biobrain_lm/.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


def _extract_reasoning_text(row: Dict) -> Optional[str]:
    # Support NuminaMath-CoT, Bespoke-Stratos, OpenR1-Math, MetaMathQA, MathInstruct, big-reasoning-traces
    for qk, ak in [
        ("problem", "solution"),
        ("question", "response"),
        ("original_question", "response"),
        ("query", "response"),
        ("instruction", "output"),
        ("problem", "answer"),
    ]:
        q = row.get(qk)
        a = row.get(ak)
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            return f"Problem:\n{q.strip()}\n\nSolution:\n{a.strip()}"
    convs = row.get("conversations") or row.get("messages")
    if isinstance(convs, list) and convs:
        parts = []
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            role = turn.get("from") or turn.get("role") or ""
            val = turn.get("value") or turn.get("content") or ""
            if isinstance(val, str) and val.strip():
                tag = "User" if role in ("human", "user") else "Assistant" if role in ("gpt", "assistant") else "System"
                parts.append(f"{tag}:\n{val.strip()}")
        if len(parts) >= 2:
            return "\n\n".join(parts)
    gens = row.get("generations")
    prob = row.get("problem")
    if isinstance(prob, str) and isinstance(gens, list) and gens and isinstance(gens[0], str):
        return f"Problem:\n{prob.strip()}\n\nSolution:\n{gens[0].strip()}"
    return None


def _extract_code_text(row: Dict) -> Optional[str]:
    for qk, ak in [
        ("instruction", "output"),
        ("problem", "solution"),
        ("query", "answer"),
        ("prompt", "response"),
    ]:
        q = row.get(qk)
        a = row.get(ak)
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            inp = row.get("input")
            if isinstance(inp, str) and inp.strip():
                return f"Task:\n{q.strip()}\n\nInput:\n{inp.strip()}\n\nCode:\n{a.strip()}"
            return f"Task:\n{q.strip()}\n\nCode:\n{a.strip()}"
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        parts = []
        for turn in msgs:
            if isinstance(turn, dict):
                role = turn.get("role", "user")
                val = turn.get("content", "")
                if isinstance(val, str) and val.strip():
                    parts.append(f"{role.capitalize()}:\n{val.strip()}")
        if len(parts) >= 2:
            return "\n\n".join(parts)
    # tiny-codes: prompt + response or text
    txt = row.get("text") or row.get("content")
    if isinstance(txt, str) and len(txt.strip()) >= 80:
        return txt.strip()
    return None


def _write_pool_bin(
    out_path: Path,
    specs: List[Tuple[str, Optional[str], str, int]],
    extractor,
    tokenizer,
    target_tokens: int,
    eos_id: int,
    batch_size: int = 256,
) -> Dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".bin.tmp")
    total_toks = 0
    total_docs = 0
    source_stats = {}
    t0 = time.perf_counter()

    with open(tmp_path, "wb") as f:
        for repo, subset, split, cap_toks in specs:
            if total_toks >= target_tokens:
                break
            src_toks = 0
            src_docs = 0
            print(f"  [Stream] {repo} ({subset or 'default'}, {split}) cap={cap_toks/1e6:.1f}M toks...", flush=True)
            try:
                ds = load_dataset(repo, subset, split=split, streaming=True) if subset else load_dataset(repo, split=split, streaming=True)
                buf: List[str] = []
                for row in ds:
                    txt = extractor(row)
                    if not txt or len(txt) < 40:
                        continue
                    buf.append(txt)
                    if len(buf) >= batch_size:
                        enc = tokenizer(buf, add_special_tokens=False)["input_ids"]
                        flat: List[int] = []
                        for ids in enc:
                            if not ids:
                                continue
                            flat.extend(ids)
                            flat.append(eos_id)
                            src_docs += 1
                        if flat:
                            arr = np.asarray(flat, dtype=np.uint16)
                            f.write(arr.tobytes())
                            n = int(arr.size)
                            src_toks += n
                            total_toks += n
                        buf.clear()
                        if src_toks >= cap_toks or total_toks >= target_tokens:
                            break
                if buf and src_toks < cap_toks and total_toks < target_tokens:
                    enc = tokenizer(buf, add_special_tokens=False)["input_ids"]
                    flat = []
                    for ids in enc:
                        if not ids:
                            continue
                        flat.extend(ids)
                        flat.append(eos_id)
                        src_docs += 1
                    if flat:
                        arr = np.asarray(flat, dtype=np.uint16)
                        f.write(arr.tobytes())
                        src_toks += int(arr.size)
                        total_toks += int(arr.size)
                source_stats[repo] = {"docs": src_docs, "tokens": src_toks, "status": "ok"}
                total_docs += src_docs
                print(f"    -> {repo}: {src_docs:,} docs, {src_toks/1e6:.2f}M tokens", flush=True)
            except Exception as e:
                source_stats[repo] = {"docs": src_docs, "tokens": src_toks, "status": f"err: {type(e).__name__}: {str(e)[:120]}"}
                total_docs += src_docs
                print(f"    -> SKIP {repo}: {type(e).__name__}: {str(e)[:120]}", flush=True)

    if total_toks > 0:
        tmp_path.replace(out_path)
    elif tmp_path.exists():
        tmp_path.unlink()

    dt = time.perf_counter() - t0
    print(f"[Done] {out_path.name}: {total_toks/1e6:.2f}M tokens, {total_docs:,} docs in {dt:.1f}s", flush=True)
    return {
        "file": str(out_path),
        "tokens": total_toks,
        "docs": total_docs,
        "build_sec": round(dt, 1),
        "sources": source_stats,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="/data/biobrain_lm/dense_stage3_shards")
    p.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--reasoning-target-m", type=int, default=120)
    p.add_argument("--code-target-m", type=int, default=120)
    args = p.parse_args()

    os.environ.setdefault("HF_HOME", "/data/huggingface_cache")
    os.environ.setdefault("HF_DATASETS_CACHE", "/data/huggingface_cache/datasets")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    assert tok.vocab_size <= 65535, f"vocab_size {tok.vocab_size} exceeds uint16"

    reasoning_specs = [
        ("bespokelabs/Bespoke-Stratos-17k", None, "train", 35_000_000),
        ("AI-MO/NuminaMath-CoT", None, "train", 45_000_000),
        ("open-r1/OpenR1-Math-220k", "default", "train", 40_000_000),
        ("meta-math/MetaMathQA", None, "train", 30_000_000),
        ("TIGER-Lab/MathInstruct", None, "train", 25_000_000),
    ]
    code_specs = [
        ("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", 45_000_000),
        ("m-a-p/CodeFeedback-Filtered-Instruction", None, "train", 45_000_000),
        ("nampdn-ai/tiny-codes", None, "train", 40_000_000),
        ("iamtarun/python_code_instructions_18k_alpaca", None, "train", 20_000_000),
        ("sahil2801/CodeAlpaca-20k", None, "train", 15_000_000),
    ]

    print(f"=== Building reasoning_cot.bin (target {args.reasoning_target_m}M tokens) ===", flush=True)
    r_meta = _write_pool_bin(
        out_dir / "reasoning_cot.bin",
        reasoning_specs,
        _extract_reasoning_text,
        tok,
        args.reasoning_target_m * 1_000_000,
        eos_id,
    )
    print(f"=== Building dense_code.bin (target {args.code_target_m}M tokens) ===", flush=True)
    c_meta = _write_pool_bin(
        out_dir / "dense_code.bin",
        code_specs,
        _extract_code_text,
        tok,
        args.code_target_m * 1_000_000,
        eos_id,
    )

    meta = {
        "tokenizer": args.tokenizer,
        "vocab_size": int(tok.vocab_size),
        "eos_token_id": int(eos_id),
        "reasoning_cot": r_meta,
        "dense_code": c_meta,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"=== Saved {out_dir / 'meta.json'} ===", flush=True)


if __name__ == "__main__":
    main()
