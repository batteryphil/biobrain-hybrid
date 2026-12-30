#!/usr/bin/env python3
"""Apples-to-apples Llama-GQA Vanilla Transformer baseline trainer matching Echo 1.0."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biobrain_hybrid import (  # noqa: E402
    VanillaTransformerConfig,
    VanillaTransformerForCausalLM,
    representation_metrics,
)


def _load_pool(patterns: List[str], min_tokens: int = 2048) -> List[Tuple[str, np.memmap]]:
    pool: List[Tuple[str, np.memmap]] = []
    seen = set()
    for pat in patterns:
        for fp in sorted(glob.glob(pat)):
            if fp in seen or not os.path.isfile(fp):
                continue
            seen.add(fp)
            if os.path.getsize(fp) < min_tokens * 2:
                continue
            arr = np.memmap(fp, dtype=np.uint16, mode="r")
            if len(arr) >= min_tokens:
                pool.append((fp, arr))
    return pool


def _sample_from_pools(
    pools: Dict[str, List[Tuple[str, np.memmap]]],
    pool_weights: Dict[str, float],
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    active = [(k, w) for k, w in pool_weights.items() if w > 0.0 and pools.get(k)]
    assert active, "No active data pools available for sampling"
    names = [k for k, _ in active]
    probs = np.array([w for _, w in active], dtype=np.float64)
    probs /= probs.sum()

    chosen_pools = rng.choice(names, size=batch_size, p=probs)
    rows = []
    for pname in chosen_pools:
        shards = pools[pname]
        if len(shards) == 1:
            _, arr = shards[0]
        else:
            lens = np.array([len(a) for _, a in shards], dtype=np.float64)
            lens /= lens.sum()
            _, arr = shards[int(rng.choice(len(shards), p=lens))]
        st = int(rng.integers(0, len(arr) - seq_len - 1))
        rows.append(np.asarray(arr[st : st + seq_len + 1], dtype=np.int64))
    batch = torch.from_numpy(np.stack(rows, axis=0)).to(device, non_blocking=True)
    return batch[:, :-1], batch[:, 1:]


def _stage_and_weights(progress: float) -> Tuple[str, Dict[str, float]]:
    if progress < 0.60:
        return "S1_foundation", {
            "fineweb": 0.60,
            "cosmopedia": 0.20,
            "finemath": 0.12,
            "code": 0.08,
            "reasoning": 0.00,
        }
    if progress < 0.85:
        return "S2_stem_code", {
            "fineweb": 0.30,
            "cosmopedia": 0.20,
            "finemath": 0.22,
            "code": 0.18,
            "reasoning": 0.10,
        }
    return "S3_reasoning_anneal", {
        "fineweb": 0.25,
        "cosmopedia": 0.15,
        "finemath": 0.20,
        "code": 0.15,
        "reasoning": 0.25,
    }


def _lr_at(step: int, total_steps: int, warmup: int, lr_max: float, lr_min: float) -> float:
    if warmup > 0 and step < warmup:
        return lr_max * float(step + 1) / float(warmup)
    if total_steps <= warmup:
        return lr_max
    prog = min(1.0, max(0.0, float(step - warmup) / float(total_steps - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return lr_min + (lr_max - lr_min) * cosine


def _atomic_save(obj: Dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _export_bf16_state_dict(model: VanillaTransformerForCausalLM) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            out[k] = v.detach().to(device="cpu", dtype=torch.bfloat16)
        else:
            out[k] = v.detach().to(device="cpu")
    return out


@torch.no_grad()
def run_eval(
    model: VanillaTransformerForCausalLM,
    val_arr: np.memmap,
    math_arr: np.memmap,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()

    def _eval_one(arr: np.memmap, prefix: str, seed: int) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        loss_sum = 0.0
        eff_sum, cos_sum = 0.0, 0.0
        n_rep = 0
        for bi in range(n_batches):
            max_start = len(arr) - seq_len - 1
            starts = rng.integers(0, max_start, size=batch_size)
            rows = np.stack([np.asarray(arr[s : s + seq_len + 1], dtype=np.int64) for s in starts], axis=0)
            t = torch.from_numpy(rows).to(device, non_blocking=True)
            x, y = t[:, :-1], t[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Call eager forward_hidden directly so torch.compile on training body never recompiles for eval bs
                h_final = model.forward_hidden(x)
                loss = model._chunked_ce(h_final.reshape(-1, model.config.d_model), y.reshape(-1))
                loss_sum += float(loss.item())
                if prefix == "val" and bi < 2:
                    rm = representation_metrics(h_final)
                    eff_sum += rm["eff_rank"]
                    cos_sum += rm["cos_offdiag"]
                    n_rep += 1
        mean_loss = loss_sum / n_batches
        mean_ppl = float(math.exp(min(20.0, mean_loss)))
        out = {
            f"{prefix}_loss": round(mean_loss, 4),
            f"{prefix}_ppl": round(mean_ppl, 3),
            # Mirrors for Echo 1.0 dashboard compatibility
            f"{prefix}_p2_loss": round(mean_loss, 4),
            f"{prefix}_p2_ppl": round(mean_ppl, 3),
        }
        if prefix == "val" and n_rep > 0:
            out["eff_rank"] = round(eff_sum / n_rep, 2)
            out["cos_offdiag"] = round(cos_sum / n_rep, 4)
        return out

    res: Dict[str, float] = {}
    res.update(_eval_one(val_arr, "val", 12345))
    res.update(_eval_one(math_arr, "math", 54321))
    model.train()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Vanilla GQA Transformer 3-Stage Baseline Trainer")
    p.add_argument("--preset", type=str, default="vanilla_150m")
    p.add_argument("--out-dir", type=str, default="/data/biobrain_lm/runs/vanilla_150m_3b")
    p.add_argument("--steps", type=int, default=122070, help="122,070 * 24,576 = 3.00B tokens")
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-max", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--milestone-toks", type=str, default="1000000000,2000000000,3000000000")
    p.add_argument("--val-bin", type=str, default="/data/biobrain_lm/data/val.bin")
    p.add_argument("--math-val-bin", type=str, default="/data/biobrain_lm/finemath4p_cache/finemath_val.bin")
    p.add_argument("--mem-fraction", type=float, default=0.92)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    assert torch.cuda.is_available(), "ROCm GPU required"
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.pid").write_text(f"{os.getpid()}\n")

    pools = {
        "fineweb": _load_pool([
            "/data/biobrain_lm/data/train_*.bin",
            "/data/biobrain_lm/stage2_corpus/fineweb_s2_*.bin",
        ]),
        "cosmopedia": _load_pool(["/data/biobrain_lm/stage2_corpus/cosmopedia_s2_*.bin"]),
        "finemath": _load_pool([
            "/data/biobrain_lm/finemath4p_cache/finemath_train.bin",
            "/data/biobrain_lm/stage2_corpus/finemath_s2_*.bin",
        ]),
        "code": _load_pool(["/data/biobrain_lm/dense_stage3_shards/dense_code.bin"]),
        "reasoning": _load_pool(["/data/biobrain_lm/dense_stage3_shards/reasoning_cot.bin"]),
    }
    pool_summary = {
        k: {"shards": len(v), "tokens_m": round(sum(len(a) for _, a in v) / 1e6, 2)}
        for k, v in pools.items()
    }
    assert pools["fineweb"], "FineWeb pool missing!"
    val_arr = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    math_arr = np.memmap(args.math_val_bin, dtype=np.uint16, mode="r")

    cfg = VanillaTransformerConfig.from_preset(args.preset)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    cfg.to_json(out_dir / "config.json")

    model = VanillaTransformerForCausalLM(cfg).to(device=device, dtype=torch.float32)
    base_params = model.count_params()
    kv_kb = round(model.kv_cache_bytes_per_tok_bf16() / 1024.0, 2)

    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr_max,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    toks_per_step = args.batch_size * args.seq_len * args.grad_accum
    milestones = [int(x.strip()) for x in args.milestone_toks.split(",") if x.strip()]
    saved_milestones = set()
    best_ppl = float("inf")
    start_step = 0
    rng = np.random.default_rng(args.seed)
    latest_path = out_dir / "latest_adamw.pt"

    if args.resume and latest_path.exists():
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_ppl = float(ck["best_ppl"])
        saved_milestones = set(int(m) for m in ck.get("saved_milestones", []))
        if ck.get("np_rng_state") is not None:
            rng.bit_generator.state = ck["np_rng_state"]
        print(f"[RESUME] Resumed from step {start_step:,} | best_val_ppl={best_ppl:.2f}", flush=True)

    run_meta = {
        "args": vars(args),
        "params": base_params,
        "kv_cache_kb_per_tok": kv_kb,
        "pools": pool_summary,
        "toks_per_step": toks_per_step,
        "total_target_tokens": args.steps * toks_per_step,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n")

    print(
        f"[START] {args.preset} | params={base_params['total']/1e6:.2f}M (body={base_params['body']/1e6:.2f}M) | "
        f"KV={kv_kb:.1f} KB/tok | compile={args.compile} | {toks_per_step:,} tok/step | "
        f"target={args.steps * toks_per_step / 1e9:.3f}B toks",
        flush=True,
    )
    print(f"[POOLS] {json.dumps(pool_summary)}", flush=True)

    # Keep compiled callable in a local variable so model.state_dict() stays clean and eager eval never recompiles.
    body_fn = torch.compile(model.forward_body) if args.compile else model.forward_body

    metrics_path = out_dir / "metrics.jsonl"
    torch.cuda.reset_peak_memory_stats(device)
    t_run = time.perf_counter()
    tok_since_t = 0
    last_loss = 0.0
    model.train()

    for step in range(start_step, args.steps):
        prog = float(step) / float(max(1, args.steps))
        stage_name, stage_w = _stage_and_weights(prog)
        lr = _lr_at(step, args.steps, args.warmup, args.lr_max, args.lr_min)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(args.grad_accum):
            x, y = _sample_from_pools(pools, stage_w, rng, args.batch_size, args.seq_len, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_final = body_fn(x)
                loss = model._chunked_ce(h_final.reshape(-1, cfg.d_model), y.reshape(-1))
                (loss / args.grad_accum).backward()
            loss_val += float(loss.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        cur = step + 1
        last_loss = loss_val
        tok_since_t += toks_per_step
        want_log = (cur == start_step + 1) or (cur % args.log_every == 0) or (cur == args.steps)
        if want_log:
            torch.cuda.synchronize()
            dt = max(time.perf_counter() - t_run, 1e-6)
            tps = tok_since_t / dt
            eta_h = ((args.steps - cur) * toks_per_step / max(tps, 1.0)) / 3600.0
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            print(
                f"step {cur:6d}/{args.steps} ({cur*toks_per_step/1e6:7.1f}M) | {stage_name:19s} | "
                f"ntp={last_loss:.4f} | lr={lr:.2e} | {tps:,.0f} tok/s | ETA={eta_h:.1f}h | {vram_mb:.0f} MB",
                flush=True,
            )

        toks_done = cur * toks_per_step
        need_ms = [ms for ms in milestones if ms not in saved_milestones and toks_done >= ms]
        if (cur % args.eval_every == 0) or (cur == args.steps) or need_ms:
            ev = run_eval(model, val_arr, math_arr, min(4, args.batch_size), args.seq_len, args.eval_batches, device)
            rec = {
                "step": cur,
                "tokens": toks_done,
                "stage": stage_name,
                "ntp_train": round(last_loss, 4),
                "lr": lr,
                **ev,
            }
            with open(metrics_path, "a") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"  [EVAL @{cur:6d} | {toks_done/1e9:.3f}B] val_ppl={ev['val_ppl']:.2f} (loss={ev['val_loss']:.4f}) | "
                f"math_ppl={ev['math_ppl']:.2f} | rank={ev.get('eff_rank', 0):.1f} cos={ev.get('cos_offdiag', 0):.3f}",
                flush=True,
            )
            if ev["val_ppl"] < best_ppl:
                best_ppl = ev["val_ppl"]
                _atomic_save(_export_bf16_state_dict(model), out_dir / "best_bf16.pt")
                print(f"  [BEST] Updated best_bf16.pt (val_ppl={best_ppl:.2f})", flush=True)

            for ms in need_ms:
                label = f"{ms/1e9:.0f}B" if ms % 1_000_000_000 == 0 else f"{ms/1e6:.0f}M"
                ms_path = out_dir / f"ckpt_{label}_bf16.pt"
                _atomic_save(_export_bf16_state_dict(model), ms_path)
                saved_milestones.add(ms)
                print(f"  [MILESTONE] Saved {ms_path.name}", flush=True)

            ck = {
                "step": cur,
                "best_ppl": best_ppl,
                "saved_milestones": list(saved_milestones),
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "opt": opt.state_dict(),
                "np_rng_state": rng.bit_generator.state,
            }
            _atomic_save(ck, latest_path)

    _atomic_save(_export_bf16_state_dict(model), out_dir / "final_3B_bf16.pt")
    print(f"[DONE] Saved final_3B_bf16.pt | best_val_ppl={best_ppl:.2f}", flush=True)


if __name__ == "__main__":
    main()
