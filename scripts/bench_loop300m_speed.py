#!/usr/bin/env python3
"""Iterative ROCm speed sweep, profiler, and 150-step convergence smoke test for BioBrain-Hybrid Loop-300M."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM
from biobrain_hybrid.primal_ops import (
    PrimalLoopOptimizer,
    convert_to_primal_p3,
    primal_step_context,
)


def _sample_batch(
    arr: np.memmap, rng: np.random.Generator, batch_size: int, seq_len: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(arr) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    rows = np.stack([np.asarray(arr[s : s + seq_len + 1], dtype=np.int64) for s in starts], axis=0)
    t = torch.from_numpy(rows).to(device, non_blocking=True)
    return t[:, :-1], t[:, 1:]


def default_pass_weights(loop_passes: int) -> Tuple[float, ...]:
    if loop_passes == 2:
        return (0.15, 0.85)
    if loop_passes == 3:
        return (0.05, 0.15, 0.80)
    if loop_passes <= 1:
        return (1.0,)
    aux_each = 0.20 / float(loop_passes - 1)
    return tuple([aux_each] * (loop_passes - 1) + [0.80])


@torch.no_grad()
def eval_val_passes(
    model: BioHybridForCausalLM,
    val_arr: np.memmap,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(12345)
    pw = default_pass_weights(model.config.loop_passes)
    keys = [f"p{i + 1}" for i in range(model.config.loop_passes)]
    sums = {k: 0.0 for k in keys}
    for _ in range(n_batches):
        x, y = _sample_batch(val_arr, rng, batch_size, seq_len, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, info = model.chunked_multipass_loss(
                x, y, pass_weights=pw, aux_subsample=1.0, checkpoint_mode="none"
            )
        for k in keys:
            sums[k] += info[k]
    model.train()
    out: Dict[str, float] = {}
    for k in keys:
        loss_k = sums[k] / n_batches
        out[f"val_{k}_loss"] = loss_k
        out[f"val_{k}_ppl"] = float(math.exp(min(20.0, loss_k)))
    return out


def build_model_and_opt(
    cfg: BioHybridConfig,
    device: torch.device,
    fp8_scope: str,
    single_pass_vote: bool,
    cache_loop_dequant: bool,
    defer_vote_accum: bool,
    total_steps: int = 150,
    lr_max: float = 1.5e-3,
    vote_gain_max: float = 2.5,
    compile_bridge: bool = False,
    compile_blocks: bool = False,
) -> Tuple[BioHybridForCausalLM, PrimalLoopOptimizer, List]:
    torch.manual_seed(42)
    model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    primal_layers = convert_to_primal_p3(
        model,
        fp8_scope=fp8_scope,
        single_pass_vote=single_pass_vote,
        cache_loop_dequant=cache_loop_dequant,
        defer_vote_accum=defer_vote_accum,
        vote_gain=vote_gain_max,
    )
    if compile_bridge and model.kan_bridge is not None:
        model.kan_bridge = torch.compile(model.kan_bridge)
    if compile_blocks:
        for i in range(len(model.blocks)):
            model.blocks[i] = torch.compile(model.blocks[i])
    opt = PrimalLoopOptimizer(
        model,
        primal_layers,
        lr_max=lr_max,
        lr_min=lr_max * 0.1,
        vote_gain_max=vote_gain_max,
        vote_gain_min=vote_gain_max * 0.4,
        warmup_steps=max(5, total_steps // 10),
        total_steps=total_steps,
    )
    return model, opt, primal_layers


def run_config(
    name: str,
    train_arr: np.memmap,
    device: torch.device,
    preset: str = "loop_300m",
    batch_size: int = 4,
    seq_len: int = 1024,
    grad_accum: int = 1,
    checkpoint_mode: str = "pass",
    aux_subsample: float = 0.25,
    fp8_scope: str = "none",
    single_pass_vote: bool = True,
    cache_loop_dequant: bool = True,
    defer_vote_accum: bool = False,
    ce_chunk_toks: int = 2048,
    compile_bridge: bool = False,
    compile_blocks: bool = False,
    vote_gain_max: float = 2.5,
    warmup: int = 5,
    steps: int = 20,
    pass_weights: Optional[Tuple[float, ...]] = None,
    profile: bool = False,
    prof_out: Optional[Path] = None,
) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cfg = BioHybridConfig.from_preset(preset)
    cfg.max_seq_len = max(cfg.max_seq_len, seq_len)
    cfg.ce_chunk_toks = ce_chunk_toks
    if pass_weights is None:
        pass_weights = default_pass_weights(cfg.loop_passes)

    result: Dict[str, Any] = {
        "name": name,
        "preset": preset,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "grad_accum": grad_accum,
        "checkpoint_mode": checkpoint_mode,
        "aux_subsample": aux_subsample,
        "fp8_scope": fp8_scope,
        "single_pass_vote": single_pass_vote,
        "cache_loop_dequant": cache_loop_dequant,
        "defer_vote_accum": defer_vote_accum,
        "ce_chunk_toks": ce_chunk_toks,
        "compile_bridge": compile_bridge,
        "compile_blocks": compile_blocks,
        "status": "ok",
    }

    try:
        model, opt, primal_layers = build_model_and_opt(
            cfg, device, fp8_scope, single_pass_vote, cache_loop_dequant, defer_vote_accum,
            total_steps=max(warmup + steps, 150),
            vote_gain_max=vote_gain_max,
            compile_bridge=compile_bridge,
            compile_blocks=compile_blocks,
        )
        model.train()
        mem_rep = opt.memory_report()
        rng = np.random.default_rng(7)
        toks_per_step = batch_size * grad_accum * seq_len

        def do_step(return_flip: bool = False):
            opt.zero_grad()
            tot_loss = 0.0
            last_info = {}
            with primal_step_context(
                primal_layers, cache_dequant=cache_loop_dequant, defer_votes=defer_vote_accum
            ):
                for _ in range(grad_accum):
                    x, y = _sample_batch(train_arr, rng, batch_size, seq_len, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss, info = model.chunked_multipass_loss(
                            x, y, pass_weights=pass_weights, aux_subsample=aux_subsample, checkpoint_mode=checkpoint_mode
                        )
                        (loss / grad_accum).backward()
                    tot_loss += float(loss.detach().item()) / grad_accum
                    last_info = info
            st = opt.step(return_flip_pct=return_flip)
            return tot_loss, last_info, st

        losses = []
        for _ in range(warmup):
            l, _, _ = do_step(False)
            losses.append(l)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        last_info = {}
        last_st = {}
        for i in range(steps):
            l, last_info, last_st = do_step(i == steps - 1)
            losses.append(l)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        tok_s = (steps * toks_per_step) / max(dt, 1e-6)
        ms_step = (dt * 1000.0) / steps

        result.update(
            {
                "tok_s": round(tok_s, 1),
                "ms_per_step": round(ms_step, 2),
                "peak_vram_mb": round(peak_mb, 1),
                "loss_start": round(losses[0], 4),
                "loss_end": round(losses[-1], 4),
                "pass_losses": {k: round(v, 4) for k, v in last_info.items()},
                "flip_pct": round(last_st.get("flip_pct", 0.0), 3),
                "memory_report": {k: round(v, 3) for k, v in mem_rep.items()},
            }
        )
        print(
            f"[{name:28s}] {tok_s:8.1f} tok/s | {ms_step:6.1f} ms/step | "
            f"peak={peak_mb:7.1f} MB | loss {losses[0]:.3f}->{losses[-1]:.3f} | "
            f"p={result['pass_losses']} | flip={result['flip_pct']:.2f}%",
            flush=True,
        )

        if profile:
            acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=acts, record_shapes=False, with_stack=False) as prof:
                for _ in range(3):
                    do_step(False)
                torch.cuda.synchronize()
            tbl = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=18)
            print(f"\n=== PROFILER TOP 18 KERNELS ({name}) ===\n{tbl}", flush=True)
            if prof_out is not None:
                prof_out.write_text(tbl)
            result["profiler_summary"] = tbl

        del model, opt, primal_layers
    except Exception as e:
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[{name:28s}] ERROR: {type(e).__name__}: {e}", flush=True)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    return result


def run_quality_smoke(
    cfg_dict: Dict[str, Any],
    train_arr: np.memmap,
    val_arr: np.memmap,
    device: torch.device,
    preset: Optional[str] = None,
    steps: int = 150,
    lr_max: float = 1.5e-3,
    vote_gain_max: float = 1.0,
    pass_weights: Optional[Tuple[float, ...]] = None,
) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    preset_use = preset or cfg_dict.get("preset", "loop_300m")
    cfg = BioHybridConfig.from_preset(preset_use)
    cfg.max_seq_len = max(cfg.max_seq_len, cfg_dict["seq_len"])
    cfg.ce_chunk_toks = cfg_dict["ce_chunk_toks"]
    pw = pass_weights or default_pass_weights(cfg.loop_passes)

    model, opt, primal_layers = build_model_and_opt(
        cfg,
        device,
        fp8_scope=cfg_dict["fp8_scope"],
        single_pass_vote=cfg_dict["single_pass_vote"],
        cache_loop_dequant=cfg_dict["cache_loop_dequant"],
        defer_vote_accum=cfg_dict["defer_vote_accum"],
        total_steps=steps,
        lr_max=lr_max,
        vote_gain_max=vote_gain_max,
        compile_bridge=cfg_dict.get("compile_bridge", False),
        compile_blocks=cfg_dict.get("compile_blocks", False),
    )

    val_bs = max(1, min(4, cfg_dict["batch_size"]))
    val_start = eval_val_passes(model, val_arr, val_bs, cfg_dict["seq_len"], n_batches=4, device=device)
    print(f"[Smoke-{steps} step   0] val={val_start}", flush=True)

    rng = np.random.default_rng(2026)
    bs = cfg_dict["batch_size"]
    ga = cfg_dict["grad_accum"]
    T = cfg_dict["seq_len"]
    toks_per_step = bs * ga * T
    history = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(steps):
        model.train()
        opt.zero_grad()
        tot_loss = 0.0
        last_info = {}
        with primal_step_context(
            primal_layers,
            cache_dequant=cfg_dict["cache_loop_dequant"],
            defer_votes=cfg_dict["defer_vote_accum"],
        ):
            for _ in range(ga):
                x, y = _sample_batch(train_arr, rng, bs, T, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, info = model.chunked_multipass_loss(
                        x, y,
                        pass_weights=pw,
                        aux_subsample=cfg_dict["aux_subsample"],
                        checkpoint_mode=cfg_dict["checkpoint_mode"],
                    )
                    (loss / ga).backward()
                tot_loss += float(loss.detach().item()) / ga
                last_info = info
        want_flip = (step == 0) or ((step + 1) % 25 == 0) or (step == steps - 1)
        st = opt.step(return_flip_pct=want_flip)
        if want_flip:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tps = ((step + 1) * toks_per_step) / max(dt, 1e-6)
            rec = {
                "step": step + 1,
                "loss": round(tot_loss, 4),
                **{f"p{i + 1}": round(last_info.get(f"p{i + 1}", 0.0), 4) for i in range(cfg.loop_passes)},
                "tok_s": round(tps, 1),
                "flip_pct": round(st.get("flip_pct", 0.0), 3),
                "lr": round(st["lr"], 6),
                "vote_gain": round(st["vote_gain"], 3),
            }
            history.append(rec)
            pstr = " ".join(f"p{i + 1}={rec[f'p{i + 1}']:.3f}" for i in range(cfg.loop_passes))
            print(
                f"[Smoke-{steps} step {step+1:3d}/{steps}] loss={tot_loss:.4f} ({pstr}) | "
                f"{tps:,.1f} tok/s | flip={rec['flip_pct']:.2f}%",
                flush=True,
            )

    torch.cuda.synchronize()
    dt_total = time.perf_counter() - t0
    sustained_tps = (steps * toks_per_step) / max(dt_total, 1e-6)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    val_end = eval_val_passes(model, val_arr, val_bs, T, n_batches=8, device=device)
    print(f"[Smoke-{steps} DONE] {sustained_tps:,.1f} tok/s | peak={peak_mb:.1f} MB | val_end={val_end}", flush=True)

    etas_hours = {
        label: round((toks / max(sustained_tps, 1.0)) / 3600.0, 2)
        for label, toks in [("1B", 1e9), ("3B", 3e9), ("6B", 6e9), ("10B", 10e9)]
    }
    print(f"[ETAs @ {sustained_tps:,.1f} tok/s] {etas_hours}", flush=True)

    return {
        "winner_config": {k: v for k, v in cfg_dict.items() if k != "profiler_summary"},
        "steps": steps,
        "total_tokens": steps * toks_per_step,
        "sustained_tok_s": round(sustained_tps, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "val_start": {k: round(v, 4) for k, v in val_start.items()},
        "val_end": {k: round(v, 4) for k, v in val_end.items()},
        "etas_hours": etas_hours,
        "history": history,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-bin", type=str, default="/data/biobrain_lm/data/train_000.bin")
    p.add_argument("--val-bin", type=str, default="/data/biobrain_lm/data/val.bin")
    p.add_argument("--out-dir", type=str, default="/data/biobrain_lm/runs/loop_300m_smoke")
    p.add_argument("--mode", type=str, default="sweep", choices=["sweep", "custom", "smoke150"])
    p.add_argument("--config-json", type=str, default="")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--mem-fraction", type=float, default=0.90)
    p.add_argument("--profile-winner", action="store_true")
    args = p.parse_args()

    assert torch.cuda.is_available(), "ROCm GPU required"
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_arr = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    val_arr = np.memmap(args.val_bin, dtype=np.uint16, mode="r")

    if args.mode == "smoke150":
        assert args.config_json, "Pass --config-json for smoke150"
        cfg_dict = json.loads(args.config_json)
        rep = run_quality_smoke(cfg_dict, train_arr, val_arr, device, steps=args.steps)
        (out_dir / "smoke_150.json").write_text(json.dumps(rep, indent=2))
        return

    if args.mode == "custom":
        cfg_dict = json.loads(args.config_json)
        res = run_config(
            train_arr=train_arr, device=device, profile=args.profile_winner,
            prof_out=out_dir / "profiler_custom.txt", **cfg_dict,
        )
        (out_dir / "custom_result.json").write_text(json.dumps(res, indent=2))
        return

    # Stage 3A: Progressive Speed Optimization Ladder
    configs = [
        # Baseline ladder (B=4, T=1024, checkpoint=pass)
        dict(name="B0_base_2pass", batch_size=4, seq_len=1024, checkpoint_mode="pass", aux_subsample=1.0, fp8_scope="none", single_pass_vote=False, cache_loop_dequant=False, defer_vote_accum=False, steps=12),
        dict(name="B1_aux_sub_025", batch_size=4, seq_len=1024, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="none", single_pass_vote=False, cache_loop_dequant=False, defer_vote_accum=False, steps=12),
        dict(name="B2_single_pass_vote", batch_size=4, seq_len=1024, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="none", single_pass_vote=True, cache_loop_dequant=False, defer_vote_accum=False, steps=12),
        dict(name="B3_cache_dequant", batch_size=4, seq_len=1024, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="none", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=False, steps=12),
        dict(name="B3b_defer_votes", batch_size=4, seq_len=1024, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="none", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=True, steps=12),
        # FP8 RDNA4 GEMMs
        dict(name="B4a_fp8_ffn", batch_size=4, seq_len=1024, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="ffn", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=False, steps=12),
        dict(name="B4b_fp8_all", batch_size=4, seq_len=1024, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="all", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=False, steps=12),
        dict(name="B4c_fp8_all_defer", batch_size=4, seq_len=1024, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="all", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=True, steps=12),
        # Batch/Seq/Checkpoint scaling
        dict(name="B5a_B8_T1024_pass_bf16", batch_size=8, seq_len=1024, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="none", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=False, steps=12),
        dict(name="B5b_B4_T1024_none_bf16", batch_size=4, seq_len=1024, checkpoint_mode="none", aux_subsample=0.25, fp8_scope="none", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=False, steps=12),
        dict(name="B5c_B8_T1024_pass_fp8all", batch_size=8, seq_len=1024, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="all", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=False, steps=12),
        dict(name="B5d_B4_T1024_none_fp8all", batch_size=4, seq_len=1024, checkpoint_mode="none", aux_subsample=0.25, fp8_scope="all", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=False, steps=12),
        dict(name="B5e_B4_T2048_pass_bf16", batch_size=4, seq_len=2048, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="none", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=False, steps=10),
        dict(name="B5f_B4_T2048_pass_fp8all", batch_size=4, seq_len=2048, checkpoint_mode="pass", aux_subsample=0.25, fp8_scope="all", single_pass_vote=True, cache_loop_dequant=True, defer_vote_accum=False, steps=10),
    ]

    results = []
    for c in configs:
        res = run_config(train_arr=train_arr, device=device, warmup=4, **c)
        results.append(res)

    ok = [r for r in results if r["status"] == "ok"]
    winner = max(ok, key=lambda r: r["tok_s"]) if ok else None
    summary = {"results": results, "winner": winner}
    (out_dir / "speed_sweep.json").write_text(json.dumps(summary, indent=2))
    if winner:
        print(f"\n>>> WINNER: {winner['name']} @ {winner['tok_s']} tok/s | peak={winner['peak_vram_mb']} MB", flush=True)
        if args.profile_winner:
            run_config(
                train_arr=train_arr,
                device=device,
                name=winner["name"] + "_prof",
                batch_size=winner["batch_size"],
                seq_len=winner["seq_len"],
                grad_accum=winner["grad_accum"],
                checkpoint_mode=winner["checkpoint_mode"],
                aux_subsample=winner["aux_subsample"],
                fp8_scope=winner["fp8_scope"],
                single_pass_vote=winner["single_pass_vote"],
                cache_loop_dequant=winner["cache_loop_dequant"],
                defer_vote_accum=winner["defer_vote_accum"],
                ce_chunk_toks=winner["ce_chunk_toks"],
                warmup=3,
                steps=3,
                profile=True,
                prof_out=out_dir / "profiler_stage3a.txt",
            )


if __name__ == "__main__":
    main()
