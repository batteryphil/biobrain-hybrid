#!/usr/bin/env python3
"""
Unified inference speed, memory, recall, math, qualitative generation, and
full-split intelligence benchmark suite for Echo-1 / BioBrain-Hybrid.

Runs end-to-end on a single checkpoint (e.g. loop_1b best_bf16.pt) and writes:
  - <out-dir>/suite_report.json
  - <out-dir>/SUMMARY.md
  - <out-dir>/eval_pass2_full.json (via scripts/eval_benchmarks.py)
  - <out-dir>/eval_pass1_ablation.json (unless --skip-ablation)
  - <out-dir>/eval_zero_stp_lesion.json (unless --skip-ablation)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM

PASSKEY_FILLER = (
    "The meadow was quiet under the late autumn sky. "
    "A breeze drifted across the wooden fence beside the narrow gravel road. "
    "Workers stacked dry firewood near the stone wall before dusk settled in. "
    "Birds gathered briefly along the telephone wire and then flew south together. "
)

GSM8K_FEWSHOT_PREFIX = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6.
#### 6

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.
#### 5

Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39.
#### 39

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8.
#### 8

"""

QUALITATIVE_PROMPTS = [
    ("science", "The discovery of deep-sea hydrothermal vents revealed that"),
    (
        "math",
        "Problem: A bakery sells boxes of 6 muffins. If Maria buys 4 boxes and gives 5 muffins away, how many muffins does she have left?\nSolution:",
    ),
    ("code", "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n"),
    ("history", "The invention of the movable-type printing press transformed Europe because"),
    (
        "reasoning",
        "All mammals are warm-blooded. Whales are mammals. Therefore, whales",
    ),
    (
        "commonsense",
        "When you put a wet towel in a warm dryer for an hour, the towel becomes",
    ),
]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    return 0.0


def _autocast_ctx(device: torch.device, dtype_mode: str):
    if device.type == "cuda" and dtype_mode in ("auto", "bf16"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _set_loop_passes(model: BioHybridForCausalLM, passes: Optional[int]) -> int:
    orig = int(model.config.loop_passes)
    if passes is not None:
        model.config.loop_passes = int(passes)
    return orig


def build_passkey_prompt(
    tokenizer,
    passkey: str,
    target_tokens: int,
    depth: float,
) -> str:
    """Build a deterministic needle-in-a-haystack prompt near target_tokens length."""
    needle = f"The secret passkey is {passkey}. Remember it. "
    suffix = "Question: What is the secret passkey?\nAnswer: The secret passkey is"
    needle_len = len(tokenizer.encode(needle, add_special_tokens=False))
    suffix_len = len(tokenizer.encode(suffix, add_special_tokens=False))
    filler_ids = tokenizer.encode(PASSKEY_FILLER, add_special_tokens=False)
    unit_len = max(1, len(filler_ids))

    avail = max(unit_len, target_tokens - needle_len - suffix_len)
    n_units = max(2, round(avail / unit_len))
    insert_idx = max(0, min(n_units, int(round(n_units * max(0.0, min(1.0, depth))))))
    before = PASSKEY_FILLER * insert_idx
    after = PASSKEY_FILLER * (n_units - insert_idx)
    return f"{before}{needle}{after}{suffix}"


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract normalized numeric answer from GSM8K CoT output (prefer #### <num>)."""
    m = re.search(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        raw = m.group(1)
    else:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
        if not nums:
            return None
        raw = nums[-1]
    cleaned = raw.replace("$", "").replace(",", "").strip()
    try:
        val = float(cleaned)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return cleaned


@torch.no_grad()
def greedy_decode_cached(
    model: BioHybridForCausalLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    eos_token_id: Optional[int] = None,
    loop_passes: Optional[int] = None,
    zero_stp: bool = False,
    dtype_mode: str = "bf16",
    stop_strings: Optional[List[str]] = None,
    tokenizer=None,
) -> Tuple[torch.Tensor, float]:
    """Greedy decode via O(1) incremental forward_step. Returns (gen_ids [B, L], decode_sec)."""
    orig = _set_loop_passes(model, loop_passes)
    device = prompt_ids.device
    model_dtype = model.emb.weight.dtype
    try:
        cache = model.init_cache(prompt_ids.size(0), device=device, dtype=model_dtype)
        with _autocast_ctx(device, dtype_mode):
            logits = None
            for t in range(prompt_ids.size(1)):
                logits = model.forward_step(prompt_ids[:, t : t + 1], cache, zero_stp=zero_stp)[:, -1, :]
            _sync(device)
            t0 = time.perf_counter()
            gen_cols: List[torch.Tensor] = []
            finished = torch.zeros(prompt_ids.size(0), dtype=torch.bool, device=device)
            for step_i in range(max_new_tokens):
                if step_i > 0:
                    logits = model.forward_step(gen_cols[-1], cache, zero_stp=zero_stp)[:, -1, :]
                nxt = logits.float().argmax(dim=-1, keepdim=True)
                if eos_token_id is not None:
                    nxt = torch.where(finished.unsqueeze(-1), torch.full_like(nxt, eos_token_id), nxt)
                    finished = finished | (nxt.squeeze(-1) == eos_token_id)
                gen_cols.append(nxt)
                if eos_token_id is not None and bool(finished.all()):
                    break
                if stop_strings and tokenizer is not None and (step_i + 1) % 8 == 0:
                    done_all = True
                    for b in range(prompt_ids.size(0)):
                        if finished[b]:
                            continue
                        seq = torch.cat([c[b] for c in gen_cols], dim=0).tolist()
                        txt = tokenizer.decode(seq, skip_special_tokens=False)
                        if any(s in txt for s in stop_strings):
                            finished[b] = True
                        else:
                            done_all = False
                    if done_all:
                        break
            _sync(device)
            dt = time.perf_counter() - t0
        gen = torch.cat(gen_cols, dim=1) if gen_cols else prompt_ids[:, :0]
        return gen, dt
    finally:
        model.config.loop_passes = orig


@torch.no_grad()
def bench_inference_speed(
    model: BioHybridForCausalLM,
    device: torch.device,
    dtype_mode: str,
    *,
    prefill_lens: Tuple[int, ...] = (128, 512, 1024, 2048),
    decode_ctxs: Tuple[int, ...] = (64, 512, 1024, 2048),
    batch_sizes: Tuple[int, ...] = (1, 4, 8, 16),
    decode_tokens: int = 64,
    batch_ctx: int = 256,
) -> Dict[str, Any]:
    """Measure prefill tok/s + TTFT, O(1) cached decode ctx scaling, and batch scaling."""
    model.eval()
    vocab = model.config.vocab_size
    max_seq = model.config.max_seq_len
    prefill_results: List[Dict[str, Any]] = []
    decode_ctx_results: List[Dict[str, Any]] = []
    decode_batch_results: List[Dict[str, Any]] = []

    # 1. Prefill (B=1, forward_hidden)
    for T in prefill_lens:
        if T > max_seq:
            continue
        x = torch.randint(0, vocab, (1, T), device=device)
        try:
            _reset_peak(device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            with _autocast_ctx(device, dtype_mode):
                _ = model.forward_hidden(x)
            _sync(device)
            n_iters = 5 if T <= 1024 else 3
            t0 = time.perf_counter()
            with _autocast_ctx(device, dtype_mode):
                for _ in range(n_iters):
                    _ = model.forward_hidden(x)
            _sync(device)
            dt = (time.perf_counter() - t0) / n_iters
            prefill_results.append(
                {
                    "seq_len": T,
                    "batch_size": 1,
                    "ttft_ms": round(dt * 1000.0, 2),
                    "prefill_tok_s": round(T / max(dt, 1e-9), 1),
                    "peak_vram_gb": _peak_gb(device),
                }
            )
            print(
                f"  [Prefill T={T:4d}] {T / max(dt, 1e-9):9.1f} tok/s | TTFT={dt * 1000:7.2f} ms | peakVRAM={_peak_gb(device):.2f} GB",
                flush=True,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                prefill_results.append({"seq_len": T, "error": "OOM"})
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                raise

    # 2. Cached O(1) decode context scaling (B=1, Pass-2 & Pass-1)
    for passes in (2, 1):
        orig = _set_loop_passes(model, passes)
        try:
            for ctx in decode_ctxs:
                if ctx + decode_tokens >= max_seq:
                    continue
                try:
                    _reset_peak(device)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    prompt = torch.randint(0, vocab, (1, ctx), device=device)
                    # Warmup small cache run once
                    if ctx == decode_ctxs[0]:
                        _ = greedy_decode_cached(
                            model, prompt[:, : min(8, ctx)], 4, loop_passes=passes, dtype_mode=dtype_mode
                        )
                    gen, dt = greedy_decode_cached(
                        model, prompt, decode_tokens, loop_passes=passes, dtype_mode=dtype_mode
                    )
                    n_gen = int(gen.size(1))
                    tok_s = n_gen / max(dt, 1e-9)
                    ms_tok = (dt * 1000.0) / max(n_gen, 1)
                    decode_ctx_results.append(
                        {
                            "loop_passes": passes,
                            "prefill_ctx": ctx,
                            "decode_tokens": n_gen,
                            "decode_tok_s": round(tok_s, 2),
                            "ms_per_tok": round(ms_tok, 2),
                            "peak_vram_gb": _peak_gb(device),
                        }
                    )
                    print(
                        f"  [Decode p={passes} ctx={ctx:4d} B=1] {tok_s:6.2f} tok/s | {ms_tok:6.2f} ms/tok | peakVRAM={_peak_gb(device):.2f} GB",
                        flush=True,
                    )
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        decode_ctx_results.append({"loop_passes": passes, "prefill_ctx": ctx, "error": "OOM"})
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    else:
                        raise
        finally:
            model.config.loop_passes = orig

    # 3. Cached O(1) decode batch scaling (Pass-2)
    for B in batch_sizes:
        if batch_ctx + decode_tokens >= max_seq:
            continue
        try:
            _reset_peak(device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            prompt = torch.randint(0, vocab, (B, batch_ctx), device=device)
            gen, dt = greedy_decode_cached(
                model, prompt, decode_tokens, loop_passes=model.config.loop_passes, dtype_mode=dtype_mode
            )
            n_gen = int(gen.size(1))
            agg_tok_s = (B * n_gen) / max(dt, 1e-9)
            per_stream = n_gen / max(dt, 1e-9)
            decode_batch_results.append(
                {
                    "batch_size": B,
                    "prefill_ctx": batch_ctx,
                    "decode_tokens": n_gen,
                    "agg_tok_s": round(agg_tok_s, 2),
                    "per_stream_tok_s": round(per_stream, 2),
                    "peak_vram_gb": _peak_gb(device),
                }
            )
            print(
                f"  [Decode p={model.config.loop_passes} ctx={batch_ctx} B={B:2d}] agg={agg_tok_s:7.2f} tok/s | per_stream={per_stream:6.2f} tok/s | peakVRAM={_peak_gb(device):.2f} GB",
                flush=True,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                decode_batch_results.append({"batch_size": B, "prefill_ctx": batch_ctx, "error": "OOM"})
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"  [Decode B={B:2d}] OOM", flush=True)
            else:
                raise

    kv_kb = round(model.kv_cache_bytes_per_tok_bf16() / 1024.0, 2)
    stp_mb = round(model.stp_state_fixed_bytes_fp32() / (1024.0 * 1024.0), 3)
    # Reference 1B Llama-style GQA Transformer: 22 layers * 2 (K,V) * 8 kv_heads * 64 head_dim * 2B = 45 KB (or 128 KB for 8kv/128d):
    # Llama-3.2-1B exact: 16 layers, 8 kv_heads, head_dim=64 -> 16*2*8*64*2 = 32 KB/tok BF16
    # TinyLlama-1.1B exact: 22 layers, 4 kv_heads, head_dim=64 -> 22*2*4*64*2 = 22 KB/tok BF16
    # Standard 20-layer full MHA (d=2048): 20*2*2048*2 = 160 KB/tok BF16
    # Standard 22-layer GQA (8 kv, d_h=128): 22*2*8*128*2 = 88 KB/tok BF16
    return {
        "kv_cache_kb_per_tok_bf16": kv_kb,
        "stp_state_fixed_mb_fp32": stp_mb,
        "reference_kv_kb_per_tok_bf16": {
            "llama_3_2_1b_16L_8kv_64d": 32.0,
            "tinyllama_1_1b_22L_4kv_64d": 22.0,
            "standard_22L_8kv_128d_gqa": 88.0,
            "standard_20L_2048d_mha": 160.0,
        },
        "prefill": prefill_results,
        "decode_context_scaling": decode_ctx_results,
        "decode_batch_scaling": decode_batch_results,
    }


def eval_passkey(
    model: BioHybridForCausalLM,
    tokenizer,
    device: torch.device,
    dtype_mode: str,
    *,
    lengths: Tuple[int, ...] = (256, 512, 1024, 1536),
    depths: Tuple[float, ...] = (0.1, 0.5, 0.9),
) -> Dict[str, Any]:
    """Deterministic 5-digit passkey recall across lengths x depths for Pass-2, Pass-1, Zero-STP."""
    configs = [
        ("pass2", 2, False),
        ("pass1", 1, False),
        ("zero_stp", 2, True),
    ]
    out: Dict[str, Any] = {}
    for label, passes, zero_stp in configs:
        hits = 0
        details: List[Dict[str, Any]] = []
        idx = 0
        for L in lengths:
            if L + 16 >= model.config.max_seq_len:
                continue
            for d in depths:
                key = f"{41000 + idx * 733}"
                idx += 1
                prompt = build_passkey_prompt(tokenizer, key, L, d)
                ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                gen, _ = greedy_decode_cached(
                    model,
                    ids,
                    12,
                    eos_token_id=tokenizer.eos_token_id,
                    loop_passes=passes,
                    zero_stp=zero_stp,
                    dtype_mode=dtype_mode,
                )
                pred = tokenizer.decode(gen[0].tolist(), skip_special_tokens=True)
                ok = key in pred
                hits += int(ok)
                details.append({"len": int(ids.size(1)), "depth": d, "key": key, "ok": ok, "pred": pred.strip()[:40]})
        total = len(details)
        acc = round(100.0 * hits / total, 2) if total else 0.0
        out[label] = {"hits": hits, "total": total, "acc_pct": acc, "details": details}
        print(f"  [Passkey {label:8s}] {hits}/{total} ({acc:.1f}%)", flush=True)
    return out


def eval_gsm8k_fewshot(
    model: BioHybridForCausalLM,
    tokenizer,
    device: torch.device,
    dtype_mode: str,
    *,
    limit: int = 100,
    batch_size: int = 8,
    max_new_tokens: int = 192,
) -> Dict[str, Any]:
    """4-shot CoT GSM8K exact match via left-padded batched cached greedy decode."""
    import datasets

    t0 = time.perf_counter()
    ds = datasets.load_dataset("openai/gsm8k", "main", split="test")
    rows = list(ds) if limit <= 0 else list(ds.select(range(min(limit, len(ds)))))
    eos_id = int(tokenizer.eos_token_id or 0)
    correct = 0
    total = len(rows)
    samples: List[Dict[str, Any]] = []

    for i in range(0, total, batch_size):
        chunk = rows[i : i + batch_size]
        enc_list: List[List[int]] = []
        golds: List[Optional[str]] = []
        for r in chunk:
            prompt = f"{GSM8K_FEWSHOT_PREFIX}Question: {r['question'].strip()}\nAnswer:"
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            max_p = max(64, model.config.max_seq_len - max_new_tokens - 4)
            enc_list.append(ids[-max_p:])
            golds.append(extract_gsm8k_answer(r["answer"]))

        max_l = max(len(e) for e in enc_list)
        padded = torch.full((len(chunk), max_l), eos_id, dtype=torch.long, device=device)
        for b, e in enumerate(enc_list):
            padded[b, max_l - len(e) :] = torch.tensor(e, dtype=torch.long, device=device)

        gen, _ = greedy_decode_cached(
            model,
            padded,
            max_new_tokens,
            eos_token_id=eos_id,
            loop_passes=model.config.loop_passes,
            dtype_mode=dtype_mode,
            stop_strings=["\nQuestion:", "\n\nQuestion:"],
            tokenizer=tokenizer,
        )
        for b, (r, gold) in enumerate(zip(chunk, golds)):
            txt = tokenizer.decode(gen[b].tolist(), skip_special_tokens=True)
            cut = txt.split("\nQuestion:")[0].split("\n\nQuestion:")[0]
            pred = extract_gsm8k_answer(cut)
            ok = (gold is not None) and (pred == gold)
            correct += int(ok)
            if len(samples) < 5:
                samples.append({"question": r["question"][:120], "gold": gold, "pred": pred, "ok": ok, "output": cut[:240]})

    sec = round(time.perf_counter() - t0, 1)
    acc = round(100.0 * correct / max(total, 1), 2)
    print(f"  [GSM8K 4-shot] {correct}/{total} ({acc:.2f}%) ({sec:.1f}s)", flush=True)
    return {"total": total, "correct": correct, "acc_pct": acc, "max_new_tokens": max_new_tokens, "sec": sec, "samples": samples}


def run_qualitative_showcase(
    model: BioHybridForCausalLM,
    tokenizer,
    device: torch.device,
    dtype_mode: str,
    max_new_tokens: int = 96,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for tag, prompt in QUALITATIVE_PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        row: Dict[str, Any] = {"tag": tag, "prompt": prompt}
        for p_label, passes in (("pass2", 2), ("pass1", 1)):
            gen, dt = greedy_decode_cached(
                model,
                ids,
                max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                loop_passes=passes,
                dtype_mode=dtype_mode,
            )
            txt = tokenizer.decode(gen[0].tolist(), skip_special_tokens=True)
            row[p_label] = txt
            row[f"{p_label}_tok_s"] = round(int(gen.size(1)) / max(dt, 1e-9), 2)
        results.append(row)
        print(f"  [Sample {tag:11s}] p2={row['pass2'][:90].replace(chr(10), ' ')}", flush=True)
    return results


def _run_eval_subprocess(
    ckpt: str,
    config: Optional[str],
    preset: str,
    tokenizer_name: str,
    tasks: str,
    batch_size: int,
    dtype_mode: str,
    out_path: Path,
    label: str,
    loop_passes: Optional[int] = None,
    zero_stp: bool = False,
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "scripts" / "eval_benchmarks.py"),
        "--ckpt",
        ckpt,
        "--preset",
        preset,
        "--tokenizer",
        tokenizer_name,
        "--tasks",
        tasks,
        "--batch-size",
        str(batch_size),
        "--dtype",
        dtype_mode,
        "--label",
        label,
        "--out",
        str(out_path),
    ]
    if config:
        cmd += ["--config", config]
    if loop_passes is not None:
        cmd += ["--loop-passes", str(loop_passes)]
    if zero_stp:
        cmd += ["--zero-stp"]
    print(f"[Suite] Running: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.check_call(cmd, env=env)
    return json.loads(out_path.read_text())


def _write_summary_md(report: Dict[str, Any], out_path: Path) -> None:
    lines: List[str] = [
        f"# Echo-1 Suite Report — `{report['label']}`",
        "",
        f"- **Device:** `{report['device']}` | **Dtype:** `{report['dtype']}`",
        f"- **Params:** `{report['params']['total'] / 1e6:.2f}M` total (`body={report['params']['body'] / 1e6:.2f}M`)",
        f"- **BF16 KV Cache:** `{report['speed']['kv_cache_kb_per_tok_bf16']} KB/tok` | **Fixed STP State:** `{report['speed']['stp_state_fixed_mb_fp32']} MB`",
        "",
        "## 1. Inference Speed & Memory",
        "",
        "| Mode | Config | tok/s | Latency | Peak VRAM |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for r in report["speed"].get("prefill", []):
        if "error" in r:
            lines.append(f"| Prefill | `B=1 T={r['seq_len']}` | {r['error']} | - | - |")
        else:
            lines.append(f"| Prefill | `B=1 T={r['seq_len']}` | `{r['prefill_tok_s']:,.1f}` | `{r['ttft_ms']:.1f} ms` | `{r['peak_vram_gb']:.2f} GB` |")
    for r in report["speed"].get("decode_context_scaling", []):
        if "error" in r:
            lines.append(f"| Decode | `p={r['loop_passes']} ctx={r['prefill_ctx']} B=1` | {r['error']} | - | - |")
        else:
            lines.append(f"| Decode | `p={r['loop_passes']} ctx={r['prefill_ctx']} B=1` | `{r['decode_tok_s']:.2f}` | `{r['ms_per_tok']:.2f} ms/tok` | `{r['peak_vram_gb']:.2f} GB` |")
    for r in report["speed"].get("decode_batch_scaling", []):
        if "error" in r:
            lines.append(f"| Decode Batch | `ctx={r['prefill_ctx']} B={r['batch_size']}` | {r['error']} | - | - |")
        else:
            lines.append(
                f"| Decode Batch | `ctx={r['prefill_ctx']} B={r['batch_size']}` | `{r['agg_tok_s']:.2f}` (`{r['per_stream_tok_s']:.2f}`/s) | - | `{r['peak_vram_gb']:.2f} GB` |"
            )

    if "passkey" in report:
        lines += ["", "## 2. Passkey Recall", "", "| Mode | Hits | Accuracy |", "| :--- | ---: | ---: |"]
        for k, v in report["passkey"].items():
            lines.append(f"| `{k}` | `{v['hits']}/{v['total']}` | `{v['acc_pct']:.1f}%` |")

    if "gsm8k" in report:
        g = report["gsm8k"]
        lines += ["", "## 3. GSM8K 4-Shot Math", "", f"- **Exact Match:** `{g['correct']}/{g['total']}` (`{g['acc_pct']:.2f}%`, `{g['sec']}s`)"]

    if report.get("eval_pass2"):
        ep = report["eval_pass2"]
        lines += ["", "## 4. Full-Split Zero-Shot Benchmarks (Pass-2)", "", "| Benchmark | n | Metric | Value |", "| :--- | ---: | :--- | ---: |"]
        wt = ep.get("perplexity", {}).get("wikitext2_test")
        if wt:
            lines.append(f"| `wikitext2_test` | `{wt['tokens']}` tok | PPL | `{wt['ppl']}` |")
        for b in ep.get("benchmarks", []):
            norm = b.get("acc_norm_pct", b.get("acc_pct"))
            lines.append(f"| `{b['benchmark']}` | `{b['total']}` | acc / norm | `{b['acc_pct']:.2f}%` / `{norm:.2f}%` |")
        lam = ep.get("lambada_openai_full")
        if lam:
            lines.append(f"| `{lam['benchmark']}` | `{lam['total']}` | exact / ppl | `{lam['acc_pct']:.2f}%` / `{lam['last_word_ppl']}` |")

    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Unified Echo-1 speed + intelligence benchmark suite")
    p.add_argument("--ckpt", type=str, default=None, help="Checkpoint path (.pt). Required unless --quick-smoke.")
    p.add_argument("--preset", type=str, default="loop_1b")
    p.add_argument("--config", type=str, default=None, help="Optional config.json path (overrides --preset)")
    p.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", type=str, default="bf16", choices=["auto", "bf16", "fp32"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-tasks", type=str, default="all+mmlu")
    p.add_argument("--gsm8k-limit", type=int, default=100, help="0 = full 1,319 test split")
    p.add_argument("--skip-ablation", action="store_true")
    p.add_argument("--skip-benchmarks", action="store_true")
    p.add_argument("--quick-smoke", action="store_true", help="Tiny synthetic CPU/GPU sanity check")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)

    if args.quick_smoke:
        cfg = BioHybridConfig(
            vocab_size=256,
            emb_dim=64,
            d_model=64,
            n_layers=6,
            ca3_layers=(2, 5),
            n_heads_ca3=4,
            kv_heads_ca3=2,
            stp_heads=4,
            stp_dk=8,
            ffn_bio=128,
            ffn_ca3=128,
            max_seq_len=256,
            loop_start=1,
            loop_end=4,
            loop_passes=2,
            use_kan_bridge=True,
            bridge_rank=16,
            bridge_grid=4,
            use_attn_res=True,
            attn_res_block_size=2,
        )
        model = BioHybridForCausalLM(cfg).to(device)
        speed = bench_inference_speed(
            model,
            device,
            "fp32",
            prefill_lens=(16, 32),
            decode_ctxs=(16, 32),
            batch_sizes=(1, 2),
            decode_tokens=8,
            batch_ctx=16,
        )
        report = {
            "label": "quick_smoke",
            "device": str(device),
            "dtype": "fp32",
            "params": model.count_params(),
            "speed": speed,
        }
        (out_dir / "suite_report.json").write_text(json.dumps(report, indent=2))
        _write_summary_md(report, out_dir / "SUMMARY.md")
        print(f"[Suite] quick_smoke OK -> {out_dir / 'suite_report.json'}", flush=True)
        return

    if not args.ckpt:
        raise ValueError("--ckpt is required unless --quick-smoke is set")

    t_start = time.perf_counter()
    cfg = BioHybridConfig.from_json(args.config) if args.config else BioHybridConfig.from_preset(args.preset)
    model_dtype = torch.bfloat16 if (device.type == "cuda" and args.dtype == "bf16") else torch.float32
    print(f"[Suite] Loading {args.ckpt} onto {device} ({model_dtype})...", flush=True)
    model = BioHybridForCausalLM(cfg).to(device=device, dtype=model_dtype)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    del sd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    report: Dict[str, Any] = {
        "label": Path(args.ckpt).stem,
        "ckpt": str(args.ckpt),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": args.dtype,
        "params": model.count_params(),
    }

    print("=== Section A: Inference Speed & Memory ===", flush=True)
    report["speed"] = bench_inference_speed(model, device, args.dtype)

    print("=== Section B: Passkey / Needle-in-a-Haystack Recall ===", flush=True)
    report["passkey"] = eval_passkey(model, tok, device, args.dtype)

    print("=== Section C: GSM8K 4-Shot Math ===", flush=True)
    report["gsm8k"] = eval_gsm8k_fewshot(
        model,
        tok,
        device,
        args.dtype,
        limit=args.gsm8k_limit,
        batch_size=max(1, min(args.batch_size, 8)),
    )

    print("=== Section D: Qualitative Generation Showcase (Pass-2 vs Pass-1) ===", flush=True)
    report["samples"] = run_qualitative_showcase(model, tok, device, args.dtype)

    # Free GPU before spawning eval_benchmarks.py subprocesses
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not args.skip_benchmarks:
        print("=== Section E: Full Intelligence Benchmarks ===", flush=True)
        report["eval_pass2"] = _run_eval_subprocess(
            args.ckpt,
            args.config,
            args.preset,
            args.tokenizer,
            args.eval_tasks,
            args.batch_size,
            args.dtype,
            out_dir / "eval_pass2_full.json",
            label=f"{report['label']}_pass2",
        )
        if not args.skip_ablation:
            report["eval_pass1_ablation"] = _run_eval_subprocess(
                args.ckpt,
                args.config,
                args.preset,
                args.tokenizer,
                "wikitext2,piqa,arc_easy,arc_challenge,sciq,lambada",
                args.batch_size,
                args.dtype,
                out_dir / "eval_pass1_ablation.json",
                label=f"{report['label']}_pass1",
                loop_passes=1,
            )
            report["eval_zero_stp_lesion"] = _run_eval_subprocess(
                args.ckpt,
                args.config,
                args.preset,
                args.tokenizer,
                "wikitext2,piqa,arc_easy,sciq,lambada",
                args.batch_size,
                args.dtype,
                out_dir / "eval_zero_stp_lesion.json",
                label=f"{report['label']}_zero_stp",
                zero_stp=True,
            )

    report["wall_sec"] = round(time.perf_counter() - t_start, 1)
    (out_dir / "suite_report.json").write_text(json.dumps(report, indent=2))
    _write_summary_md(report, out_dir / "SUMMARY.md")
    print(f"[Suite] DONE in {report['wall_sec']}s -> {out_dir / 'suite_report.json'}", flush=True)


if __name__ == "__main__":
    main()
