#!/usr/bin/env python3
"""
Portable 100%-full-split 10-benchmark zero-shot evaluator for BioBrain-Hybrid.

Zero subsampling by default — evaluates every item in every standard split:
  1. PIQA validation (1,838)           - acc & acc_norm
  2. ARC-Easy test (2,376)             - acc & acc_norm
  3. ARC-Challenge test (1,172)        - acc & acc_norm
  4. SciQ test (1,000)                 - with_support & no_support (acc & acc_norm)
  5. HellaSwag validation (10,042)     - acc & acc_norm
  6. LAMBADA-OpenAI test (5,153)       - exact match & last-word PPL
  7. WinoGrande xl validation (1,267)  - lm-eval suffix log-prob scoring
  8. OpenBookQA main test (500)        - acc & acc_norm
  9. BoolQ validation (3,270)          - " yes" vs " no" log-prob scoring
 10. WikiText-2 raw-v1 test (~305K tok)- non-overlapping causal PPL

Supports loading directly from a HuggingFace repo (--hf-repo) or a local
checkpoint (--ckpt + --preset), with optional causal STP lesion (--zero-stp).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from biobrain_hybrid import (
    BioHybridConfig,
    BioHybridForCausalLM,
    Echo2Config,
    Echo2ForCausalLM,
    VanillaTransformerConfig,
    VanillaTransformerForCausalLM,
)

ALL_TASKS = (
    "wikitext2",
    "piqa",
    "arc_easy",
    "arc_challenge",
    "sciq",
    "hellaswag",
    "lambada",
    "winogrande",
    "openbookqa",
    "boolq",
)

EXTRA_TASKS = ("mmlu",)
VALID_TASKS = ALL_TASKS + EXTRA_TASKS


def _autocast_ctx(device: torch.device, dtype_mode: str):
    if device.type == "cuda" and dtype_mode in ("auto", "bf16"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def _score_choice_batch(
    model: BioHybridForCausalLM,
    tokenizer,
    pairs: List[Tuple[str, str]],
    device: torch.device,
    max_seq_len: int,
    batch_size: int = 32,
    zero_stp: bool = False,
    dtype_mode: str = "auto",
) -> List[Tuple[float, float]]:
    """Return (sum_logp, mean_logp) for each (prompt, continuation) pair."""
    pad_id = int(tokenizer.eos_token_id or 0)
    tokenized: List[Tuple[List[int], int]] = []
    for prompt, cont in pairs:
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(cont, add_special_tokens=False)
        if not c_ids:
            tokenized.append(([pad_id, pad_id], 0))
            continue
        # Left-truncate prompt if needed while preserving the full continuation.
        max_p = max(1, max_seq_len - len(c_ids))
        full = (p_ids[-max_p:] + c_ids)[-max_seq_len:]
        c_len = min(len(c_ids), len(full) - 1)
        if c_len <= 0:
            tokenized.append(([pad_id, pad_id], 0))
        else:
            tokenized.append((full, c_len))

    results: List[Tuple[float, float]] = []
    for i in range(0, len(tokenized), batch_size):
        chunk = tokenized[i : i + batch_size]
        max_len = max(len(f) for f, _ in chunk)
        bs = len(chunk)
        xs = np.full((bs, max_len - 1), pad_id, dtype=np.int64)
        ys = np.full((bs, max_len - 1), -100, dtype=np.int64)
        c_lens: List[int] = []
        for b, (full, c_len) in enumerate(chunk):
            L = len(full)
            xs[b, : L - 1] = full[:-1]
            if c_len > 0:
                ys[b, L - 1 - c_len : L - 1] = full[-c_len:]
            c_lens.append(c_len)

        xt = torch.from_numpy(xs).to(device)
        yt = torch.from_numpy(ys).to(device)
        with _autocast_ctx(device, dtype_mode):
            h = model.forward_hidden(xt, zero_stp=zero_stp)
            valid_mask = yt != -100
            if not valid_mask.any():
                results.extend([(-1e9, -1e9)] * bs)
                continue
            logits_v = model._proj_head(h[valid_mask]).float()
            lp_v = -F.cross_entropy(logits_v, yt[valid_mask], reduction="none")

        offset = 0
        for c_len in c_lens:
            if c_len <= 0:
                results.append((-1e9, -1e9))
            else:
                seg = lp_v[offset : offset + c_len]
                offset += c_len
                s = float(seg.sum().item())
                results.append((s, s / float(c_len)))
    return results


def eval_mc_dataset(
    model: BioHybridForCausalLM,
    tokenizer,
    name: str,
    ds,
    item_fn: Callable[[Dict[str, Any]], Tuple[str, List[str], int]],
    device: torch.device,
    chance_pct: float,
    max_seq_len: int,
    batch_size: int = 32,
    zero_stp: bool = False,
    dtype_mode: str = "auto",
) -> Dict[str, Any]:
    """Evaluate a multiple-choice split using sum log-prob (acc) and length-norm (acc_norm)."""
    t0 = time.perf_counter()
    pairs: List[Tuple[str, str]] = []
    meta: List[Tuple[int, int, int]] = []
    for row in ds:
        prompt, choices, label = item_fn(row)
        start = len(pairs)
        for c in choices:
            pairs.append((prompt, c))
        meta.append((start, len(choices), int(label)))

    scores = _score_choice_batch(
        model, tokenizer, pairs, device, max_seq_len, batch_size, zero_stp, dtype_mode
    )
    ok_raw = 0
    ok_norm = 0
    for start, k, gold in meta:
        sl = scores[start : start + k]
        if int(np.argmax([x[0] for x in sl])) == gold:
            ok_raw += 1
        if int(np.argmax([x[1] for x in sl])) == gold:
            ok_norm += 1
    n = len(meta)
    return {
        "benchmark": name,
        "total": n,
        "correct_acc": ok_raw,
        "acc_pct": round(100.0 * ok_raw / n, 2),
        "correct_acc_norm": ok_norm,
        "acc_norm_pct": round(100.0 * ok_norm / n, 2),
        "chance_pct": chance_pct,
        "sec": round(time.perf_counter() - t0, 1),
    }


def eval_winogrande_dataset(
    model: BioHybridForCausalLM,
    tokenizer,
    ds,
    device: torch.device,
    max_seq_len: int,
    batch_size: int = 32,
    zero_stp: bool = False,
    dtype_mode: str = "auto",
) -> Dict[str, Any]:
    """Exact lm-eval suffix log-probability scoring for WinoGrande."""
    t0 = time.perf_counter()
    pairs: List[Tuple[str, str]] = []
    meta: List[int] = []
    for row in ds:
        sent = row["sentence"]
        idx = sent.index("_")
        prefix = sent[:idx].rstrip()
        suffix = sent[idx + 1 :]
        opts = [row["option1"].strip(), row["option2"].strip()]
        for opt in opts:
            if suffix.strip():
                prompt = f"{prefix} {opt}" if prefix else opt
                cont = suffix
            else:
                prompt = prefix
                cont = f" {opt}" if prefix else opt
            pairs.append((prompt, cont))
        meta.append(int(row["answer"]) - 1)

    scores = _score_choice_batch(
        model, tokenizer, pairs, device, max_seq_len, batch_size, zero_stp, dtype_mode
    )
    ok_raw = 0
    for i, gold in enumerate(meta):
        s0, s1 = scores[2 * i][0], scores[2 * i + 1][0]
        if (0 if s0 >= s1 else 1) == gold:
            ok_raw += 1
    n = len(meta)
    return {
        "benchmark": "winogrande_xl_val_full",
        "total": n,
        "correct_acc": ok_raw,
        "acc_pct": round(100.0 * ok_raw / n, 2),
        "chance_pct": 50.0,
        "sec": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def eval_lambada_dataset(
    model: BioHybridForCausalLM,
    tokenizer,
    ds,
    device: torch.device,
    max_seq_len: int,
    batch_size: int = 32,
    zero_stp: bool = False,
    dtype_mode: str = "auto",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pad_id = int(tokenizer.eos_token_id or 0)
    items: List[Tuple[List[int], int]] = []
    for row in ds:
        txt = row["text"].strip()
        sp = txt.rfind(" ")
        if sp <= 0:
            continue
        p_ids = tokenizer.encode(txt[:sp], add_special_tokens=False)
        t_ids = tokenizer.encode(" " + txt[sp + 1 :], add_special_tokens=False)
        if not t_ids:
            continue
        full = (p_ids + t_ids)[-max_seq_len:]
        t_len = min(len(t_ids), len(full) - 1)
        if t_len > 0:
            items.append((full, t_len))

    correct = 0
    lp_sum = 0.0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        bs = len(chunk)
        max_len = max(len(f) for f, _ in chunk)
        xs = np.full((bs, max_len - 1), pad_id, dtype=np.int64)
        ys = np.full((bs, max_len - 1), -100, dtype=np.int64)
        t_lens: List[int] = []
        for b, (full, t_len) in enumerate(chunk):
            L = len(full)
            xs[b, : L - 1] = full[:-1]
            ys[b, L - 1 - t_len : L - 1] = full[-t_len:]
            t_lens.append(t_len)

        xt = torch.from_numpy(xs).to(device)
        yt = torch.from_numpy(ys).to(device)
        with _autocast_ctx(device, dtype_mode):
            h = model.forward_hidden(xt, zero_stp=zero_stp)
            mask = yt != -100
            logits_v = model._proj_head(h[mask]).float()
            y_v = yt[mask]
            preds_v = logits_v.argmax(dim=-1)
            lp_v = -F.cross_entropy(logits_v, y_v, reduction="none")

        offset = 0
        for t_len in t_lens:
            if bool((preds_v[offset : offset + t_len] == y_v[offset : offset + t_len]).all().item()):
                correct += 1
            lp_sum += float(lp_v[offset : offset + t_len].mean().item())
            offset += t_len

    n = len(items)
    return {
        "benchmark": "lambada_openai_test_full",
        "exact_match": correct,
        "total": n,
        "acc_pct": round(100.0 * correct / n, 2),
        "last_word_ppl": round(math.exp(min(-lp_sum / max(n, 1), 20.0)), 3),
        "sec": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def eval_wikitext2_dataset(
    model: BioHybridForCausalLM,
    tokenizer,
    ds,
    device: torch.device,
    max_seq_len: int,
    batch_size: int = 16,
    zero_stp: bool = False,
    dtype_mode: str = "auto",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    text = "\n\n".join(row["text"] for row in ds if row["text"])
    ids = np.array(tokenizer.encode(text, add_special_tokens=False), dtype=np.int64)
    stride = max_seq_len
    n_seqs = (len(ids) - 1) // stride
    if n_seqs <= 0:
        raise ValueError("WikiText-2 tokenized stream too short for max_seq_len.")
    ids = ids[: n_seqs * stride + 1]

    loss_sum = 0.0
    tok_count = 0
    for i in range(0, n_seqs, batch_size):
        bs = min(batch_size, n_seqs - i)
        xs = np.stack([ids[(i + b) * stride : (i + b + 1) * stride] for b in range(bs)], axis=0)
        ys = np.stack([ids[(i + b) * stride + 1 : (i + b + 1) * stride + 1] for b in range(bs)], axis=0)
        xt = torch.from_numpy(xs).to(device)
        yt = torch.from_numpy(ys).to(device)
        with _autocast_ctx(device, dtype_mode):
            loss = model.chunked_loss(xt, yt, zero_stp=zero_stp)
        n_t = bs * stride
        loss_sum += float(loss.item()) * n_t
        tok_count += n_t

    mean_loss = loss_sum / tok_count
    return {
        "loss": round(mean_loss, 4),
        "ppl": round(math.exp(min(mean_loss, 20.0)), 3),
        "tokens": tok_count,
        "sec": round(time.perf_counter() - t0, 1),
    }


def piqa_item(row):
    return f"Goal: {row['goal'].strip()}\nSolution:", [f" {row['sol1'].strip()}", f" {row['sol2'].strip()}"], row["label"]


def arc_item(row):
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    return f"Question: {row['question'].strip()}\nAnswer:", [f" {t.strip()}" for t in texts], labels.index(row["answerKey"])


def openbookqa_item(row):
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    return f"Question: {row['question_stem'].strip()}\nAnswer:", [f" {t.strip()}" for t in texts], labels.index(row["answerKey"])


def sciq_support_item(row):
    sup = (row.get("support") or "").strip()
    prefix = f"{sup}\n" if sup else ""
    choices = [
        f" {row['distractor1'].strip()}",
        f" {row['distractor2'].strip()}",
        f" {row['distractor3'].strip()}",
        f" {row['correct_answer'].strip()}",
    ]
    return f"{prefix}Question: {row['question'].strip()}\nAnswer:", choices, 3


def sciq_nosupport_item(row):
    choices = [
        f" {row['distractor1'].strip()}",
        f" {row['distractor2'].strip()}",
        f" {row['distractor3'].strip()}",
        f" {row['correct_answer'].strip()}",
    ]
    return f"Question: {row['question'].strip()}\nAnswer:", choices, 3


def hellaswag_item(row):
    return row["ctx"].strip(), [f" {e.strip()}" for e in row["endings"]], int(row["label"])


def boolq_item(row):
    q = row["question"].strip()
    q_end = "" if q.endswith("?") else "?"
    prompt = f"{row['passage'].strip()}\nQuestion: {q}{q_end}\nAnswer:"
    return prompt, [" no", " yes"], (1 if row["answer"] else 0)


def mmlu_item(row):
    subj = str(row["subject"]).replace("_", " ")
    c = row["choices"]
    prompt = (
        f"The following are multiple choice questions (with answers) about {subj}.\n\n"
        f"{row['question'].strip()}\n"
        f"A. {c[0].strip()}\n"
        f"B. {c[1].strip()}\n"
        f"C. {c[2].strip()}\n"
        f"D. {c[3].strip()}\n"
        f"Answer:"
    )
    return prompt, [" A", " B", " C", " D"], int(row["answer"])


def main() -> None:
    p = argparse.ArgumentParser(description="100%-full-split 10-benchmark (+MMLU) BioBrain-Hybrid evaluator")
    p.add_argument("--hf-repo", type=str, default="batteryphil/BioBrain-Hybrid-50M-1B")
    p.add_argument("--ckpt", type=str, default=None, help="Local model.pt path (overrides --hf-repo)")
    p.add_argument("--config", type=str, default=None, help="Optional config.json path (overrides --preset)")
    p.add_argument("--arch", type=str, default="biobrain", choices=["biobrain", "vanilla", "echo2"])
    p.add_argument("--preset", type=str, default="50m")
    p.add_argument("--loop-passes", type=int, default=None, help="Override cfg.loop_passes (e.g. 1 vs 2 ablation)")
    p.add_argument("--max-len", type=int, default=None, help="Cap evaluation sequence length (<= cfg.max_seq_len)")
    p.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--tasks", type=str, default="all", help="Comma-separated task list, 'all', or 'all+mmlu'")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp32"])
    p.add_argument("--zero-stp", action="store_true", help="Causal lesion: silence all O(1) STP layers")
    p.add_argument("--label", type=str, default=None)
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = p.parse_args()

    import datasets

    if args.tasks == "all":
        tasks = list(ALL_TASKS)
    elif args.tasks == "all+mmlu":
        tasks = list(ALL_TASKS) + ["mmlu"]
    else:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in VALID_TASKS]
    if unknown:
        raise ValueError(f"Unknown tasks: {unknown}. Valid: {VALID_TASKS}")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    if args.ckpt:
        ckpt_path = Path(args.ckpt)
        if args.arch == "vanilla":
            cfg = VanillaTransformerConfig.from_json(args.config) if args.config else VanillaTransformerConfig.from_preset(args.preset)
        elif args.arch == "echo2":
            cfg = Echo2Config.from_json(args.config) if args.config else Echo2Config.from_preset(args.preset)
        else:
            cfg = BioHybridConfig.from_json(args.config) if args.config else BioHybridConfig.from_preset(args.preset)
        label = args.label or ckpt_path.stem
    else:
        from huggingface_hub import hf_hub_download

        ckpt_path = Path(hf_hub_download(args.hf_repo, "model.pt"))
        cfg_path = Path(args.config) if args.config else Path(hf_hub_download(args.hf_repo, "config.json"))
        cfg = BioHybridConfig.from_json(cfg_path)
        label = args.label or args.hf_repo

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    model_dtype = torch.bfloat16 if (device.type == "cuda" and args.dtype == "bf16") else torch.float32
    if args.arch == "vanilla":
        model = VanillaTransformerForCausalLM(cfg).to(device=device, dtype=model_dtype)
    elif args.arch == "echo2":
        model = Echo2ForCausalLM(cfg).to(device=device, dtype=model_dtype)
    else:
        model = BioHybridForCausalLM(cfg).to(device=device, dtype=model_dtype)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    del sd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if args.loop_passes is not None and args.arch != "vanilla":
        # Override after strict load so pass_embedding shape from checkpoint matches cleanly
        model.config.loop_passes = int(args.loop_passes)
    model.eval()

    max_len = min(int(args.max_len), cfg.max_seq_len) if args.max_len is not None else cfg.max_seq_len
    t_all = time.perf_counter()
    report: Dict[str, Any] = {
        "label": label,
        "zero_stp": args.zero_stp,
        "loop_passes": model.config.loop_passes,
        "max_len": max_len,
        "params": model.count_params(),
        "kv_cache_kb_per_tok_bf16": round(model.kv_cache_bytes_per_tok_bf16() / 1024.0, 2),
        "perplexity": {},
        "benchmarks": [],
    }

    print(
        f"[Eval] {label} | device={device} | loop_passes={model.config.loop_passes} | "
        f"max_len={max_len} | zero_stp={args.zero_stp} | tasks={tasks}",
        flush=True,
    )

    if "wikitext2" in tasks:
        ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        res = eval_wikitext2_dataset(
            model, tok, ds, device, max_len, max(1, args.batch_size // 2), args.zero_stp, args.dtype
        )
        report["perplexity"]["wikitext2_test"] = res
        print(f"  [wikitext2_test_full     ] toks={res['tokens']} | ppl={res['ppl']} ({res['sec']:.1f}s)", flush=True)

    mc_specs: List[Tuple[str, str, Callable[[], Any], Callable, float]] = [
        ("piqa", "piqa_val_full", lambda: datasets.load_dataset("baber/piqa", split="validation"), piqa_item, 50.0),
        ("arc_easy", "arc_easy_test_full", lambda: datasets.load_dataset("allenai/ai2_arc", "ARC-Easy", split="test"), arc_item, 25.0),
        ("arc_challenge", "arc_challenge_test_full", lambda: datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"), arc_item, 25.0),
        ("sciq", "sciq_test_with_support", lambda: datasets.load_dataset("allenai/sciq", split="test"), sciq_support_item, 25.0),
        ("sciq", "sciq_test_no_support", lambda: datasets.load_dataset("allenai/sciq", split="test"), sciq_nosupport_item, 25.0),
        ("hellaswag", "hellaswag_val_full", lambda: datasets.load_dataset("Rowan/hellaswag", split="validation"), hellaswag_item, 25.0),
        ("openbookqa", "openbookqa_test_full", lambda: datasets.load_dataset("allenai/openbookqa", "main", split="test"), openbookqa_item, 25.0),
        ("boolq", "boolq_val_full", lambda: datasets.load_dataset("google/boolq", split="validation"), boolq_item, 50.0),
        ("mmlu", "mmlu_test_full", lambda: datasets.load_dataset("cais/mmlu", "all", split="test"), mmlu_item, 25.0),
    ]
    cached_sciq = None
    for key, name, loader, fn, chance in mc_specs:
        if key not in tasks:
            continue
        if key == "sciq":
            if cached_sciq is None:
                cached_sciq = loader()
            ds = cached_sciq
        else:
            ds = loader()
        res = eval_mc_dataset(
            model, tok, name, ds, fn, device, chance, max_len, args.batch_size, args.zero_stp, args.dtype
        )
        report["benchmarks"].append(res)
        print(
            f"  [{name:24s}] n={res['total']:5d} | acc={res['acc_pct']:5.2f}% | "
            f"acc_norm={res['acc_norm_pct']:5.2f}% ({res['sec']:.1f}s)",
            flush=True,
        )

    if "winogrande" in tasks:
        ds = datasets.load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        res = eval_winogrande_dataset(
            model, tok, ds, device, max_len, args.batch_size, args.zero_stp, args.dtype
        )
        report["benchmarks"].append(res)
        print(
            f"  [{res['benchmark']:24s}] n={res['total']:5d} | acc={res['acc_pct']:5.2f}% ({res['sec']:.1f}s)",
            flush=True,
        )

    if "lambada" in tasks:
        ds = datasets.load_dataset("EleutherAI/lambada_openai", "en", split="test")
        lam = eval_lambada_dataset(
            model, tok, ds, device, max_len, args.batch_size, args.zero_stp, args.dtype
        )
        report["lambada_openai_full"] = lam
        print(
            f"  [{lam['benchmark']:24s}] n={lam['total']:5d} | exact={lam['acc_pct']:5.2f}% "
            f"({lam['exact_match']}/{lam['total']}) | last_ppl={lam['last_word_ppl']} ({lam['sec']:.1f}s)",
            flush=True,
        )

    report["wall_sec"] = round(time.perf_counter() - t_all, 1)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2))
        print(f"[Eval] Saved {out_p} ({report['wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
