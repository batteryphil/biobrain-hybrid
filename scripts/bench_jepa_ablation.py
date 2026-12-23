#!/usr/bin/env python3
"""Controlled apples-to-apples ablation for Hybrid NTP + JEPA on BioBrain-Hybrid Loop-150M."""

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
import torch.nn.functional as F

from biobrain_hybrid import (
    BioHybridConfig,
    BioHybridForCausalLM,
    HybridJEPAPredictor,
    JEPAConfig,
    representation_metrics,
)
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


def _jepa_lambda_at(
    step: int, total_steps: int, lam_max: float, warmup: int, anneal_frac: float, start_step: int = 0
) -> float:
    if lam_max <= 0.0 or step < start_step:
        return 0.0
    rel = step - start_step
    if warmup > 0 and rel < warmup:
        return lam_max * float(rel + 1) / float(warmup)
    if anneal_frac > 0.0:
        start_anneal = int(total_steps * (1.0 - anneal_frac))
        if step >= start_anneal:
            prog = float(step - start_anneal) / float(max(1, total_steps - start_anneal))
            return lam_max * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return lam_max


def _lr_at(step: int, total_steps: int, lr_max: float, lr_min: float, warmup: int) -> float:
    if step < warmup:
        return lr_max * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def evaluate_suite(
    model: BioHybridForCausalLM,
    jepa: Optional[HybridJEPAPredictor],
    val_arr: np.memmap,
    math_arr: np.memmap,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    if jepa is not None:
        jepa.eval()

    def _eval_one(arr: np.memmap, prefix: str, seed: int) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        p1_sum, p2_sum = 0.0, 0.0
        eff_sum, cos_sum, t1_sum = 0.0, 0.0, 0.0
        n_rep = 0
        for bi in range(n_batches):
            x, y = _sample_batch(arr, rng, batch_size, seq_len, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_final, pass_h = model.forward_hidden(x, return_pass_hiddens=True, checkpoint_mode="none")
                y_flat = y.reshape(-1)
                l_p2 = model._chunked_ce(h_final.reshape(-1, model.config.emb_dim), y_flat)
                h_p1 = model.norm_f(pass_h[0].reshape(-1, model.config.d_model))
                if model.factorized:
                    h_p1 = model.head_dn(h_p1)
                l_p1 = model._chunked_ce(h_p1, y_flat)
                p1_sum += float(l_p1.item())
                p2_sum += float(l_p2.item())
                if bi < 2:
                    rm = representation_metrics(h_final)
                    eff_sum += rm["eff_rank"]
                    cos_sum += rm["cos_offdiag"]
                    if jepa is not None:
                        _, ji = jepa(h_final, h_pass1=pass_h[0], h_pre_coda=pass_h[-1])
                        t1_sum += ji.get("jepa_top1_acc", 0.0)
                    n_rep += 1
        p1 = p1_sum / n_batches
        p2 = p2_sum / n_batches
        out = {
            f"{prefix}_p1_loss": round(p1, 4),
            f"{prefix}_p2_loss": round(p2, 4),
            f"{prefix}_p2_ppl": round(float(math.exp(min(20.0, p2))), 2),
            f"{prefix}_loop_gain": round(p1 - p2, 4),
        }
        if prefix == "val" and n_rep > 0:
            out["eff_rank"] = round(eff_sum / n_rep, 2)
            out["cos_offdiag"] = round(cos_sum / n_rep, 4)
            if jepa is not None:
                out["jepa_val_top1"] = round(t1_sum / n_rep, 4)
        return out

    res = {}
    res.update(_eval_one(val_arr, "val", 12345))
    res.update(_eval_one(math_arr, "math", 54321))
    model.train()
    if jepa is not None:
        jepa.train()
    return res


def run_variant(
    name: str,
    train_arr: np.memmap,
    val_arr: np.memmap,
    math_arr: np.memmap,
    device: torch.device,
    optimizer_kind: str = "adamw",  # "adamw" | "primal"
    preset: str = "loop_150m",
    batch_size: int = 6,
    seq_len: int = 1024,
    grad_accum: int = 4,
    steps: int = 120,
    lr_max: float = 1.2e-3,
    vote_gain_max: float = 1.0,
    aux_subsample: float = 0.125,
    pass_weights: Tuple[float, ...] = (0.15, 0.85),
    jepa_lambda: float = 0.0,
    jepa_mode: str = "ema_infonce",
    jepa_horizons: Tuple[int, ...] = (4, 8),
    jepa_proj_dim: int = 256,
    jepa_n_anchors: int = 512,
    jepa_temperature: float = 0.07,
    jepa_ema_decay: float = 0.99,
    jepa_loop_weight: float = 0.35,
    jepa_tap: str = "post_coda",
    jepa_warmup: int = 20,
    jepa_anneal_frac: float = 0.0,
    jepa_start_step: int = 0,
    eval_batches: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)

    cfg = BioHybridConfig.from_preset(preset)
    cfg.max_seq_len = max(cfg.max_seq_len, seq_len)
    model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)

    jepa: Optional[HybridJEPAPredictor] = None
    if jepa_lambda > 0.0:
        jcfg = JEPAConfig(
            mode=jepa_mode,
            horizons=tuple(jepa_horizons),
            proj_dim=jepa_proj_dim,
            n_anchors=jepa_n_anchors,
            temperature=jepa_temperature,
            ema_decay=jepa_ema_decay,
            loop_weight=jepa_loop_weight,
            tap=jepa_tap,
        )
        jepa = HybridJEPAPredictor(cfg.d_model, jcfg).to(device=device, dtype=torch.bfloat16)

    if optimizer_kind == "primal":
        primal_layers = convert_to_primal_p3(
            model, fp8_scope="none", single_pass_vote=False, cache_loop_dequant=True, vote_gain=vote_gain_max
        )
        opt_p = PrimalLoopOptimizer(
            model, primal_layers, lr_max=lr_max, lr_min=lr_max * 0.1,
            vote_gain_max=vote_gain_max, vote_gain_min=vote_gain_max * 0.4,
            warmup_steps=max(8, steps // 10), total_steps=steps,
        )
        jepa_opt = torch.optim.AdamW(jepa.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True) if jepa is not None else None
        opt_aw = None
    else:
        primal_layers = []
        opt_p = None
        jepa_opt = None
        params = list(model.parameters()) + (list(jepa.parameters()) if jepa is not None else [])
        opt_aw = torch.optim.AdamW(params, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.05, fused=True)

    eval_bs = min(4, batch_size)
    eval_0 = evaluate_suite(model, jepa, val_arr, math_arr, eval_bs, seq_len, n_batches=4, device=device)

    rng = np.random.default_rng(2026)  # IDENTICAL batch stream across every variant!
    toks_per_step = batch_size * grad_accum * seq_len
    warmup_lr = max(8, steps // 10)
    stride = max(1, int(round(1.0 / max(aux_subsample, 1e-4)))) if aux_subsample < 1.0 else 1
    history: List[Dict[str, Any]] = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    train_time_acc = 0.0
    for step in range(steps):
        ts = time.perf_counter()
        lam = _jepa_lambda_at(step, steps, jepa_lambda, jepa_warmup, jepa_anneal_frac, jepa_start_step)
        if opt_aw is not None:
            lr = _lr_at(step, steps, lr_max, lr_max * 0.1, warmup_lr)
            for pg in opt_aw.param_groups:
                pg["lr"] = lr
            opt_aw.zero_grad(set_to_none=True)
        else:
            opt_p.zero_grad()
            if jepa_opt is not None:
                lr = _lr_at(step, steps, lr_max, lr_max * 0.1, warmup_lr)
                for pg in jepa_opt.param_groups:
                    pg["lr"] = lr
                jepa_opt.zero_grad(set_to_none=True)

        ntp_sum = 0.0
        jepa_sum = 0.0
        t1_sum = 0.0
        ctx_mgr = primal_step_context(primal_layers, cache_dequant=True) if primal_layers else None
        if ctx_mgr is not None:
            ctx_mgr.__enter__()
        try:
            for _ in range(grad_accum):
                x, y = _sample_batch(train_arr, rng, batch_size, seq_len, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_final, pass_h = model.forward_hidden(x, return_pass_hiddens=True, checkpoint_mode="none")
                    y_flat = y.reshape(-1)
                    l_p2 = model._chunked_ce(h_final.reshape(-1, model.config.emb_dim), y_flat)
                    loss_ntp = pass_weights[-1] * l_p2
                    if len(pass_h) > 1 and pass_weights[0] > 0.0:
                        hp = pass_h[0].reshape(-1, model.config.d_model)
                        if stride > 1:
                            hp = hp[::stride]
                            yp = y_flat[::stride]
                        else:
                            yp = y_flat
                        hp = model.norm_f(hp)
                        if model.factorized:
                            hp = model.head_dn(hp)
                        l_p1 = model._chunked_ce(hp, yp)
                        loss_ntp = loss_ntp + pass_weights[0] * l_p1
                    loss_tot = loss_ntp
                    if jepa is not None and lam > 0.0:
                        l_j, ji = jepa(h_final, h_pass1=pass_h[0], h_pre_coda=pass_h[-1])
                        loss_tot = loss_tot + lam * l_j
                        jepa_sum += ji.get("jepa_total_loss", 0.0) / grad_accum
                        t1_sum += ji.get("jepa_top1_acc", 0.0) / grad_accum
                    (loss_tot / grad_accum).backward()
                ntp_sum += float(loss_ntp.detach().item()) / grad_accum
        finally:
            if ctx_mgr is not None:
                ctx_mgr.__exit__(None, None, None)

        if opt_aw is not None:
            # Decoupled gradient clipping so JEPA never fakes a win via NTP norm rescaling.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if jepa is not None:
                torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
            opt_aw.step()
            flip_pct = 0.0
        else:
            want_flip = (step + 1) % max(1, steps // 3) == 0 or (step == steps - 1)
            st = opt_p.step(return_flip_pct=want_flip)
            flip_pct = st.get("flip_pct", 0.0)
            if jepa_opt is not None and jepa is not None:
                torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
                jepa_opt.step()

        if jepa is not None and jepa.use_ema:
            jepa.update_ema()

        torch.cuda.synchronize()
        train_time_acc += time.perf_counter() - ts

        if (step + 1) in (steps // 2, steps):
            nb_eval = eval_batches if (step + 1) == steps else min(16, eval_batches)
            ev = evaluate_suite(model, jepa, val_arr, math_arr, eval_bs, seq_len, n_batches=nb_eval, device=device)
            tps = ((step + 1) * toks_per_step) / max(train_time_acc, 1e-6)
            rec = {
                "step": step + 1,
                "ntp_train": round(ntp_sum, 4),
                "jepa_train": round(jepa_sum, 4),
                "jepa_top1": round(t1_sum, 4),
                "lam": round(lam, 5),
                "tok_s": round(tps, 1),
                "flip_pct": round(flip_pct, 3),
                **ev,
            }
            history.append(rec)
            print(
                f"  [{name:24s} @{step+1:3d}/{steps}] val={ev['val_p2_ppl']:6.1f} (Δ={ev['val_loop_gain']:+.3f}) | "
                f"math={ev['math_p2_ppl']:6.1f} | rank={ev.get('eff_rank',0):5.1f} | "
                f"t1={ev.get('jepa_val_top1',0):.3f} | {tps:,.0f} tok/s",
                flush=True,
            )

    sustained_tps = (steps * toks_per_step) / max(train_time_acc, 1e-6)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    final_ev = history[-1]
    res = {
        "name": name,
        "optimizer": optimizer_kind,
        "jepa_lambda": jepa_lambda,
        "jepa_mode": jepa_mode if jepa_lambda > 0 else "none",
        "jepa_horizons": list(jepa_horizons),
        "jepa_tap": jepa_tap,
        "jepa_temperature": jepa_temperature,
        "jepa_ema_decay": jepa_ema_decay,
        "jepa_loop_weight": jepa_loop_weight,
        "jepa_warmup": jepa_warmup,
        "jepa_anneal_frac": jepa_anneal_frac,
        "jepa_start_step": jepa_start_step,
        "steps": steps,
        "total_tokens": steps * toks_per_step,
        "sustained_tok_s": round(sustained_tps, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "eval_0": eval_0,
        "final": final_ev,
        "history": history,
    }
    del model, jepa, opt_aw, opt_p, jepa_opt, primal_layers
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-bin", type=str, default="/data/biobrain_lm/data/train_000.bin")
    p.add_argument("--val-bin", type=str, default="/data/biobrain_lm/data/val.bin")
    p.add_argument("--math-bin", type=str, default="/data/biobrain_lm/finemath4p_cache/finemath_val.bin")
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--variants-json", type=str, required=True)
    args = p.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.92)
    dev = torch.device("cuda")
    train_arr = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    val_arr = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    math_arr = np.memmap(args.math_bin, dtype=np.uint16, mode="r")

    variants = json.loads(args.variants_json)
    results = []
    for v in variants:
        print(f"\n>>> RUNNING {v['name']} ...", flush=True)
        r = run_variant(train_arr=train_arr, val_arr=val_arr, math_arr=math_arr, device=dev, **v)
        results.append(r)
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"results": results}, indent=2))

    print("\n=== SUMMARY ===")
    for r in results:
        f = r["final"]
        print(
            f"{r['name']:26s} | val={f['val_p2_ppl']:6.1f} (Δ={f['val_loop_gain']:+.4f}) | "
            f"math={f['math_p2_ppl']:6.1f} | rank={f.get('eff_rank',0):5.1f} | "
            f"cos={f.get('cos_offdiag',0):.3f} | t1={f.get('jepa_val_top1',0):.3f} | "
            f"flip={f.get('flip_pct',0):.2f}% | {r['sustained_tok_s']:7.0f} tok/s | {r['peak_vram_mb']:6.0f} MB"
        )


if __name__ == "__main__":
    main()
