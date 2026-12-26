#!/usr/bin/env python3
"""Build & rigorously audit the Echo 1.0 SFT dataset on CPU (/data only, 0 MB VRAM).

Uses Echo 1.0's verified native format:
    User:\\n{u}\\n\\nAssistant:\\n{a}<|endoftext|>
Zero cold-start special tokens, zero cross-doc packing, zero truncated answers,
and zero benchmark leakage (GSM8K train split only; zero SciQ/ARC/PIQA/HellaSwag/Winogrande/BoolQ).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HOME", "/data/huggingface_cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/data/huggingface_cache/datasets")

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sft_echo1 import EOS_ID, VOCAB_SIZE, encode_conversation

REFUSAL_PATTERNS = (
    "as an ai language model",
    "as an ai assistant, i cannot",
    "i cannot fulfill this request",
    "i'm sorry, but as an ai",
    "i apologize, but i cannot",
)

GENERIC_SYSTEM_PREFIXES = (
    "you are a helpful ai assistant",
    "you are a helpful assistant",
    "you are an ai assistant",
)

_GSM8K_CALC_RE = re.compile(r"<<[^>]*>>")


def _norm_key(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()[:24]


def _is_refusal(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in REFUSAL_PATTERNS)


def _extract_turns_from_messages(messages: Sequence[Dict[str, Any]]) -> Optional[List[Tuple[str, str]]]:
    """Convert HuggingFace messages list into clean alternating (user, assistant) turns."""
    sys_txt = ""
    cleaned: List[Tuple[str, str]] = []
    for m in messages:
        role = str(m.get("role", "")).strip().lower()
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            low = content.lower()
            if not any(low.startswith(gp) and len(content) < 120 for gp in GENERIC_SYSTEM_PREFIXES):
                sys_txt = content if not sys_txt else f"{sys_txt}\n{content}"
            continue
        if role in ("user", "human"):
            cleaned.append(("user", content))
        elif role in ("assistant", "gpt", "model"):
            if _is_refusal(content):
                return None
            cleaned.append(("assistant", content))
        else:
            return None

    # Pair strictly alternating user -> assistant turns
    pairs: List[Tuple[str, str]] = []
    i = 0
    while i + 1 < len(cleaned):
        r0, c0 = cleaned[i]
        r1, c1 = cleaned[i + 1]
        if r0 != "user" or r1 != "assistant":
            return None
        if i == 0 and sys_txt:
            c0 = f"{sys_txt}\n\n{c0}"
        pairs.append((c0, c1))
        i += 2
    if not pairs or i != len(cleaned):
        return None
    return pairs


def _clean_gsm8k_answer(ans: str) -> str:
    # Remove <<48/2=24>> calculator markup so a 150M model never learns to emit raw tags
    cleaned = _GSM8K_CALC_RE.sub("", ans).strip()
    if "####" in cleaned:
        body, final = cleaned.rsplit("####", 1)
        body = body.strip()
        final = final.strip()
        if body and final:
            return f"{body}\n\nFinal answer: {final}"
    return cleaned


_PY_CODE_LINE_RE = re.compile(r"^\s*(?:def |class |import |from \S+ import |for \w+ in |while |if __name__)", re.M)


def _format_python_code(output: str) -> str:
    txt = output.strip()
    if txt.startswith("# Python code\n"):
        txt = txt[len("# Python code\n") :].strip()
    # Only wrap in ```python fences when the response actually starts/contains code lines (never prose containing "for ")
    if "```" not in txt and _PY_CODE_LINE_RE.search(txt):
        return f"```python\n{txt}\n```"
    return txt


def _try_load_smoltalk(cfg: str, split: str = "train"):
    try:
        return load_dataset("HuggingFaceTB/smoltalk", cfg, split=split)
    except Exception as e:
        print(f"  [Warn] Could not load smoltalk/{cfg}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        return None


def main() -> None:
    p = argparse.ArgumentParser(description="Build & verify Echo 1.0 SFT dataset on CPU")
    p.add_argument("--out-dir", type=str, default="/data/biobrain_lm/sft_echo1")
    p.add_argument("--target-total", type=int, default=40000)
    p.add_argument("--max-len", type=int, default=768)
    p.add_argument("--min-len", type=int, default=24)
    p.add_argument("--min-sup", type=int, default=8)
    p.add_argument("--val-frac", type=float, default=0.025)
    p.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    target_chat = int(round(args.target_total * 0.50))       # 20,000
    target_math = int(round(args.target_total * 0.25))       # 10,000
    target_code = int(round(args.target_total * 0.15))       #  6,000
    target_sum = args.target_total - target_chat - target_math - target_code  # 4,000

    seen_hashes = set()
    dup_dropped = 0
    len_dropped = 0
    refusal_or_bad = 0
    buckets: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, str]]] = defaultdict(list)
    source_raw_counts: Counter = Counter()

    def _try_add(tag: str, turns: Optional[List[Tuple[str, str]]], limit: int) -> bool:
        nonlocal dup_dropped, len_dropped, refusal_or_bad
        if len(buckets[tag]) >= limit:
            return False
        if not turns:
            refusal_or_bad += 1
            return False
        # Hash full normalized conversation so multi-turn chats starting with "Hi" are NOT falsely deduped
        h = _norm_key("\n||\n".join(f"{u}\n>>\n{a}" for u, a in turns))
        if h in seen_hashes:
            dup_dropped += 1
            return False
        enc = encode_conversation(turns, tok, max_len=args.max_len, eos_id=EOS_ID, min_sup_tokens=args.min_sup)
        if enc is None:
            len_dropped += 1
            return False
        ids, lbls = enc
        if len(ids) < args.min_len:
            len_dropped += 1
            return False
        seen_hashes.add(h)
        buckets[tag].append((
            torch.tensor(ids, dtype=torch.int32),
            torch.tensor(lbls, dtype=torch.int32),
            tag,
        ))
        source_raw_counts[tag] += 1
        return True

    # 1. everyday-conversations (multi-turn crisp chat)
    print("[1/4] Loading chat / summarization / rewrite sources...", flush=True)
    ds_everyday = _try_load_smoltalk("everyday-conversations", "train")
    if ds_everyday is not None:
        idxs = list(range(len(ds_everyday)))
        rng.shuffle(idxs)
        for idx in idxs:
            if len(buckets["everyday_chat"]) >= 2200:
                break
            _try_add("everyday_chat", _extract_turns_from_messages(ds_everyday[idx]["messages"]), 2200)
        print(f"  everyday_chat kept: {len(buckets['everyday_chat'])}", flush=True)

    # 2. smol-summarize + smol-rewrite
    for cfg_name, lim in (("smol-summarize", target_sum // 2), ("smol-rewrite", target_sum - target_sum // 2)):
        ds_sub = _try_load_smoltalk(cfg_name, "train")
        if ds_sub is not None:
            idxs = list(range(len(ds_sub)))
            rng.shuffle(idxs)
            for idx in idxs:
                if len(buckets[cfg_name]) >= lim:
                    break
                _try_add(cfg_name, _extract_turns_from_messages(ds_sub[idx]["messages"]), lim)
            print(f"  {cfg_name} kept: {len(buckets[cfg_name])}", flush=True)

    # 3. GSM8K TRAIN split ONLY (zero test leakage!)
    print("[2/4] Loading openai/gsm8k (TRAIN split ONLY)...", flush=True)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_idxs = list(range(len(ds_gsm)))
    rng.shuffle(gsm_idxs)
    for idx in gsm_idxs:
        r = ds_gsm[idx]
        q = str(r.get("question", "")).strip()
        a = _clean_gsm8k_answer(str(r.get("answer", "")))
        if q and a:
            _try_add("math_gsm8k", [(q, a)], target_math)
    print(f"  math_gsm8k kept: {len(buckets['math_gsm8k'])} / {len(ds_gsm)} train rows", flush=True)

    # 4. Python code instructions (already cached on /data)
    print("[3/4] Loading iamtarun/python_code_instructions_18k_alpaca...", flush=True)
    ds_py = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_idxs = list(range(len(ds_py)))
    rng.shuffle(py_idxs)
    for idx in py_idxs:
        if len(buckets["python_code"]) >= target_code:
            break
        r = ds_py[idx]
        inst = str(r.get("instruction", "")).strip()
        inp = str(r.get("input", "")).strip()
        out = _format_python_code(str(r.get("output", "")))
        if not inst or not out:
            continue
        user_txt = f"{inst}\n\nInput: {inp}" if inp and inp.lower() not in ("none", "n/a", "null") else inst
        _try_add("python_code", [(user_txt, out)], target_code)
    print(f"  python_code kept: {len(buckets['python_code'])}", flush=True)

    # 5. smol-magpie-ultra (already cached on /data: 409K rows with quality/category/tokens!)
    print("[4/4] Mining HuggingFaceTB/smoltalk (smol-magpie-ultra)...", flush=True)
    ds_mag = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train")
    need_chat = max(0, target_chat - len(buckets["everyday_chat"]))
    need_math = max(0, target_math - len(buckets["math_gsm8k"]))
    need_sum = max(0, target_sum - len(buckets["smol-summarize"]) - len(buckets["smol-rewrite"]))

    # Fast single-pass scan using precomputed metadata columns
    cats = ds_mag["category"]
    quals = ds_mag["quality"]
    ctoks = ds_mag["conversation_tokens"]
    scores = ds_mag["reward_model_score"]

    cand_chat: List[Tuple[float, int]] = []
    cand_math: List[Tuple[float, int]] = []
    cand_sum: List[Tuple[float, int]] = []
    good_quals = {"excellent", "very good", "good"}
    for idx, (cat, q, ct, sc) in enumerate(zip(cats, quals, ctoks, scores)):
        if ct is None or ct < 32 or ct > 2400:
            continue
        if q is not None and str(q).lower() not in good_quals:
            continue
        sc_f = float(sc) if sc is not None else 0.0
        # Prefer conversations that already fit natively in <= max_len
        fit_bonus = 10.0 if ct <= args.max_len else 0.0
        cat_l = str(cat or "").lower()
        if "math" in cat_l:
            cand_math.append((sc_f + fit_bonus, idx))
        elif any(k in cat_l for k in ("editing", "summar", "rewrit")):
            cand_sum.append((sc_f + fit_bonus, idx))
        elif any(k in cat_l for k in ("information", "advice", "reasoning", "data-analysis", "brainstorming", "planning", "creative")):
            cand_chat.append((sc_f + fit_bonus, idx))

    def _fit_turns_no_trunc(turns: Optional[List[Tuple[str, str]]]) -> Optional[List[Tuple[str, str]]]:
        """Keep the longest prefix of complete (user, assistant) turns fitting inside max_len."""
        if not turns:
            return None
        for k in range(len(turns), 0, -1):
            enc = encode_conversation(turns[:k], tok, max_len=args.max_len, eos_id=EOS_ID, min_sup_tokens=args.min_sup)
            if enc is not None:
                return turns[:k]
        return None

    # Sort descending by reward_model_score (+ full-fit bonus), sample from top quality pool for diversity
    for name, cands, tag, need in (
        ("math", cand_math, "math_magpie", need_math),
        ("summarize/edit", cand_sum, "sum_edit_magpie", need_sum),
        ("general_qa", cand_chat, "general_qa_magpie", need_chat),
    ):
        if need <= 0 or not cands:
            continue
        cands.sort(key=lambda x: x[0], reverse=True)
        pool = cands[: max(need * 3, min(len(cands), need + 8000))]
        rng.shuffle(pool)
        for _, idx in pool:
            if len(buckets[tag]) >= need:
                break
            _try_add(tag, _fit_turns_no_trunc(_extract_turns_from_messages(ds_mag[idx]["messages"])), need)
        print(f"  {tag} kept: {len(buckets[tag])} (from {len(cands):,} quality-filtered {name} candidates)", flush=True)

    # Top up general_qa if any bucket came in short
    cur_total = sum(len(v) for v in buckets.values())
    if cur_total < args.target_total and cand_chat:
        shortfall = args.target_total - cur_total
        top_extra = [x[1] for x in cand_chat[: shortfall * 4]]
        rng.shuffle(top_extra)
        lim = len(buckets["general_qa_magpie"]) + shortfall
        for idx in top_extra:
            if len(buckets["general_qa_magpie"]) >= lim:
                break
            _try_add("general_qa_magpie", _fit_turns_no_trunc(_extract_turns_from_messages(ds_mag[idx]["messages"])), lim)

    # Stratified train / val split
    train_items: List[Tuple[torch.Tensor, torch.Tensor, str]] = []
    val_items: List[Tuple[torch.Tensor, torch.Tensor, str]] = []
    for tag in sorted(buckets.keys()):
        arr = buckets[tag]
        rng.shuffle(arr)
        n_val = max(1, int(round(len(arr) * args.val_frac))) if len(arr) >= 20 else 0
        val_items.extend(arr[:n_val])
        train_items.extend(arr[n_val:])
    rng.shuffle(train_items)
    rng.shuffle(val_items)

    # Rigorous structural audit across ALL examples
    all_items = train_items + val_items
    lens = np.array([int(x[0].numel()) for x in all_items], dtype=np.int64)
    sup_counts = np.array([int((x[1] != -100).sum().item()) for x in all_items], dtype=np.int64)
    eos_ok = sum(1 for ids, lbl, _ in all_items if int(ids[-1].item()) == EOS_ID and int(lbl[-1].item()) == EOS_ID)
    oob_count = sum(1 for ids, _, _ in all_items if bool(((ids < 0) | (ids >= VOCAB_SIZE)).any().item()))
    zero_sup_count = int((sup_counts == 0).sum())
    per_tag = dict(sorted(Counter(tag for _, _, tag in all_items).items()))

    audit = {
        "total_examples": len(all_items),
        "train_examples": len(train_items),
        "val_examples": len(val_items),
        "total_tokens": int(lens.sum()),
        "supervised_tokens": int(sup_counts.sum()),
        "supervised_pct": round(100.0 * float(sup_counts.sum()) / max(1.0, float(lens.sum())), 2),
        "len_min": int(lens.min()),
        "len_p50": int(np.percentile(lens, 50)),
        "len_p90": int(np.percentile(lens, 90)),
        "len_p99": int(np.percentile(lens, 99)),
        "len_max": int(lens.max()),
        "eos_ok_pct": round(100.0 * eos_ok / max(1, len(all_items)), 3),
        "oob_count": oob_count,
        "zero_sup_count": zero_sup_count,
        "dup_dropped": dup_dropped,
        "len_dropped": len_dropped,
        "refusal_or_bad_dropped": refusal_or_bad,
        "counts_by_source": per_tag,
        "format": "User:\\n{u}\\n\\nAssistant:\\n{a}<|endoftext|>",
        "eos_id": EOS_ID,
        "benchmark_leak_guard": "GSM8K train only; zero SciQ/ARC/PIQA/HellaSwag/Winogrande/BoolQ",
    }

    assert audit["eos_ok_pct"] == 100.0, f"EOS check failed: {audit['eos_ok_pct']}"
    assert audit["oob_count"] == 0, f"OOB tokens found: {audit['oob_count']}"
    assert audit["zero_sup_count"] == 0, f"Zero-supervised examples found: {audit['zero_sup_count']}"
    assert audit["len_max"] <= args.max_len, f"Max len exceeded: {audit['len_max']}"

    torch.save(train_items, out_dir / "train_tokens.pt")
    torch.save(val_items, out_dir / "val_tokens.pt")
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2))

    # Write human-readable preview showing exact [MASKED] vs [SUPERVISED] spans
    preview_lines: List[str] = []
    seen_tags = set()
    for ids, lbl, tag in val_items:
        if tag in seen_tags:
            continue
        seen_tags.add(tag)
        ids_l = ids.tolist()
        lbl_l = lbl.tolist()
        first_sup = next((i for i, v in enumerate(lbl_l) if v != -100), len(ids_l))
        masked_txt = tok.decode(ids_l[:first_sup], skip_special_tokens=False)
        sup_txt = tok.decode(ids_l[first_sup:], skip_special_tokens=False)
        preview_lines.append(
            f"=== [{tag}] len={len(ids_l)} sup={sum(1 for v in lbl_l if v != -100)} ===\n"
            f"[MASKED PROMPT]\n{masked_txt}\n[SUPERVISED TARGET]\n{sup_txt}\n"
        )
        if len(seen_tags) >= 6:
            break
    (out_dir / "sample_preview.txt").write_text("\n".join(preview_lines))
    print("\n[AUDIT PASSED]\n" + json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
