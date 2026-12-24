#!/usr/bin/env python3
"""Controlled 4-arm A/B benchmark for V3_Q8_0 temperature & aux-LR at step 40,000.

Loads the exact checkpoint (read-only), caches it in CPU RAM, and tests 4 arms
from identical weights, optimizer states, RNG state, and data batches.
Writes JSON summary to --out (under /data).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from biobrain_hybrid import (
    BioHybridConfig,
    BioHybridForCausalLM,
    HybridJEPAPredictor,
    JEPAConfig,
)
from biobrain_hybrid.primal_ops import primal_step_context
from biobrain_hybrid.primal_q8_ops import (
    PrimalQ8LoopOptimizer,
    convert_to_primal_q8,
)
from train_loop150m_primal import (
    _atomic_save,
    _jepa_lambda_at,
    _load_pool,
    _sample_from_pools,
    _stage_and_weights,
    run_eval,
)

ARMS: List[Dict] = [
    {
        "name": "control",
        "vg": 4.5,
        "thr": 12,
        "decay": 0.90,
        "loop_gain_exp": 1.0,
        "lr_aux": 1e-3,
        "grow_factor": 1.15,
        "rail_trigger": 122,
    },
    {
        "name": "mod_heat",
        "vg": 7.5,
        "thr": 8,
        "decay": 0.92,
        "loop_gain_exp": 0.5,
        "lr_aux": 1e-3,
        "grow_factor": 1.12,
        "rail_trigger": 122,
    },
    {
        "name": "hot_25m",
        "vg": 10.0,
        "thr": 8,
        "decay": 0.90,
        "loop_gain_exp": 0.5,
        "lr_aux": 1e-3,
        "grow_factor": 1.12,
        "rail_trigger": 122,
    },
    {
        "name": "hot_cool_aux",
        "vg": 10.0,
        "thr": 8,
        "decay": 0.90,
        "loop_gain_exp": 0.5,
        "lr_aux": 5e-4,
        "grow_factor": 1.12,
        "rail_trigger": 122,
    },
]


def _upcast_opt_fp32_copy(opt_sd: Dict) -> Dict:
    out = {k: v for k, v in opt_sd.items() if k != "state"}
    out["param_groups"] = copy.deepcopy(opt_sd.get("param_groups", []))
    new_state = {}
    for pid, st in opt_sd.get("state", {}).items():
        nst = {}
        for k, v in st.items():
            if torch.is_tensor(v):
                nst[k] = v.float().clone() if v.is_floating_point() else v.clone()
            else:
                nst[k] = copy.deepcopy(v)
        new_state[pid] = nst
    out["state"] = new_state
    return out


@torch.no_grad()
def _compute_w_stats(primal_layers) -> Dict[str, float]:
    w_max = 0.0
    w_max_layer = ""
    d_max = 0.0
    d_gt_005 = 0
    for m in primal_layers:
        d_f = m.d.float()
        cur_d_max = float(d_f.max().item())
        if cur_d_max > d_max:
            d_max = cur_d_max
        d_gt_005 += int((d_f > 0.05).sum().item())
        q_blk = m.q.view(*m.d.shape, 32).float()
        cur_w_max = float((q_blk * d_f.unsqueeze(-1)).abs().max().item())
        if cur_w_max > w_max:
            w_max = cur_w_max
    return {
        "w_max": round(w_max, 4),
        "d_max": round(d_max, 5),
        "d_gt_005_blocks": d_gt_005,
    }


def _opt_step_with_breakdown(opt_p: PrimalQ8LoopOptimizer, want_flip: bool) -> Dict[str, float]:
    if not want_flip:
        return opt_p.step(return_flip_pct=False)
    lr, gain, th, dec = opt_p._apply_schedule(opt_p.step_count)
    torch.nn.utils.clip_grad_norm_(opt_p.model.parameters(), 1.0)
    opt_p.aux_opt.step()

    flips_all = flips_loop = flips_non = 0
    elems_all = elems_loop = elems_non = 0
    for m in opt_p.primal_layers:
        nf = m.commit_votes(
            threshold=th,
            decay=dec,
            weight_decay=opt_p.discrete_wd,
            max_stride=opt_p.max_stride,
            error_feedback=opt_p.error_feedback,
            return_count=True,
        )
        ne = m.q.numel()
        flips_all += nf
        elems_all += ne
        if m.is_loop_layer:
            flips_loop += nf
            elems_loop += ne
        else:
            flips_non += nf
            elems_non += ne

    opt_p.step_count += 1
    opt_p._apply_schedule(opt_p.step_count)
    return {
        "lr": lr,
        "vote_gain": gain,
        "threshold": th,
        "decay": dec,
        "flip_pct": 100.0 * float(flips_all) / float(max(1, elems_all)),
        "flip_pct_loop": 100.0 * float(flips_loop) / float(max(1, elems_loop)),
        "flip_pct_nonloop": 100.0 * float(flips_non) / float(max(1, elems_non)),
    }


def _build_fresh(
    cfg: BioHybridConfig,
    ck: Dict,
    arm: Dict,
    device: torch.device,
    args,
):
    model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.float32)
    primal_layers = convert_to_primal_q8(
        model, headroom=1.05, cache_loop_dequant=True, scale_aware_votes=True
    )
    opt_p = PrimalQ8LoopOptimizer(
        model,
        primal_layers,
        lr_max=arm["lr_aux"],
        lr_min=arm["lr_aux"] * 0.1,
        vote_gain_start=arm["vg"],
        vote_gain_end=args.vote_gain_min,
        threshold_start=arm["thr"],
        threshold_end=args.q8_threshold_end,
        decay_start=arm["decay"],
        decay_end=args.q8_decay_end,
        discrete_wd=args.q8_discrete_wd,
        warmup_steps=args.warmup,
        total_steps=args.total_steps,
        cooldown_frac=args.q8_cooldown_frac,
        grad_accum=args.grad_accum,
        loop_gain_exp=arm["loop_gain_exp"],
    )
    jcfg = JEPAConfig(
        mode="vicreg",
        horizons=(4, 8),
        proj_dim=256,
        n_anchors=512,
        temperature=0.07,
        ema_decay=0.995,
        tap="post_coda",
    )
    jepa = HybridJEPAPredictor(cfg.d_model, jcfg).to(device=device, dtype=torch.float32)
    jepa_opt = torch.optim.AdamW(
        jepa.parameters(), lr=arm["lr_aux"], betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )

    model.load_state_dict(ck["model"])
    opt_p.aux_opt.load_state_dict(_upcast_opt_fp32_copy(ck["aux_opt"]))
    if ck.get("jepa") is not None:
        jepa.load_state_dict(ck["jepa"])
        jepa_opt.load_state_dict(_upcast_opt_fp32_copy(ck["jepa_opt"]))
    start_step = int(ck["step"])
    opt_p.step_count = start_step
    opt_p._apply_schedule(start_step)
    return model, primal_layers, opt_p, jepa, jepa_opt, start_step


def _write_json_atomic(data: Dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Controlled 4-arm V3_Q8_0 A/B benchmark")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--preset", type=str, default="loop_150m")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--min-step", type=int, default=40000)
    p.add_argument("--total-steps", type=int, default=122070)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--vote-gain-min", type=float, default=0.8)
    p.add_argument("--q8-threshold-end", type=int, default=18)
    p.add_argument("--q8-decay-end", type=float, default=0.96)
    p.add_argument("--q8-discrete-wd", type=float, default=0.02)
    p.add_argument("--q8-cooldown-frac", type=float, default=0.20)
    p.add_argument("--aux-subsample", type=float, default=0.125)
    p.add_argument("--jepa-lambda", type=float, default=0.025)
    p.add_argument("--jepa-start-step", type=int, default=1500)
    p.add_argument("--jepa-warmup", type=int, default=1000)
    p.add_argument("--jepa-anneal-frac", type=float, default=0.15)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--val-bin", type=str, default="/data/biobrain_lm/data/val.bin")
    p.add_argument("--math-val-bin", type=str, default="/data/biobrain_lm/finemath4p_cache/finemath_val.bin")
    p.add_argument("--mem-fraction", type=float, default=0.92)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    assert torch.cuda.is_available(), "ROCm GPU required"
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    device = torch.device("cuda")

    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Load] Reading checkpoint {ckpt_path} onto CPU...", flush=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    start_step = int(ck["step"])
    assert start_step >= args.min_step, f"Checkpoint step {start_step} < min_step {args.min_step}"
    print(f"[Load] Loaded step={start_step:,} | best_ppl={ck.get('best_ppl')}", flush=True)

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
    assert pools["fineweb"], "FineWeb pool missing!"
    val_arr = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    math_arr = np.memmap(args.math_val_bin, dtype=np.uint16, mode="r")

    cfg = BioHybridConfig.from_preset(args.preset)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    pass_weights = (0.15, 0.85) if cfg.loop_passes == 2 else (0.05, 0.15, 0.80)
    stride = max(1, int(round(1.0 / max(args.aux_subsample, 1e-4)))) if args.aux_subsample < 1.0 else 1
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len

    results: Dict = {
        "ckpt": str(ckpt_path),
        "start_step": start_step,
        "steps_per_arm": args.steps,
        "tokens_per_arm": args.steps * toks_per_step,
        "baseline": None,
        "arms": [],
    }

    # Baseline eval (step +0)
    print("\n=== BASELINE EVAL (step +0) ===", flush=True)
    model, primal_layers, opt_p, jepa, jepa_opt, _ = _build_fresh(cfg, ck, ARMS[0], device, args)
    base_ev = run_eval(model, val_arr, math_arr, min(4, args.batch_size), args.seq_len, args.eval_batches, device)
    base_ws = _compute_w_stats(primal_layers)
    results["baseline"] = {**base_ev, **base_ws}
    print(
        f"[BASE @{start_step}] val_p2={base_ev['val_p2_ppl']:.3f} (Δ={base_ev['val_loop_gain']:+.4f}) | "
        f"math_p2={base_ev['math_p2_ppl']:.3f} | rank={base_ev.get('eff_rank',0):.2f} cos={base_ev.get('cos_offdiag',0):.4f} | "
        f"w_max={base_ws['w_max']:.2f} d_max={base_ws['d_max']:.4f}",
        flush=True,
    )
    del model, primal_layers, opt_p, jepa, jepa_opt
    gc.collect()
    torch.cuda.empty_cache()
    _write_json_atomic(results, out_path)

    mid_step = args.steps // 2
    flip_steps = {50, mid_step, (mid_step + args.steps) // 2, args.steps}

    for arm in ARMS:
        print(f"\n=== ARM: {arm['name']} | {arm} ===", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        rng = np.random.default_rng(42)
        if "np_rng_state" in ck:
            rng.bit_generator.state = copy.deepcopy(ck["np_rng_state"])

        model, primal_layers, opt_p, jepa, jepa_opt, s0 = _build_fresh(cfg, ck, arm, device, args)
        flips_all_hist, flips_loop_hist, flips_non_hist = [], [], []
        eval_mid = None
        eval_end = None
        rebalanced = 0
        nan_seen = False

        t0 = time.perf_counter()
        for rel in range(1, args.steps + 1):
            step = s0 + rel - 1
            model.train()
            prog = float(step) / float(max(1, args.total_steps))
            _, stage_w = _stage_and_weights(prog)
            lam = _jepa_lambda_at(step, args.total_steps, args.jepa_lambda, args.jepa_start_step, args.jepa_warmup, args.jepa_anneal_frac)

            opt_p.zero_grad()
            lr_now, _ = opt_p._schedule(opt_p.step_count)
            for pg in jepa_opt.param_groups:
                pg["lr"] = lr_now
            jepa_opt.zero_grad(set_to_none=True)

            ntp_val = 0.0
            with primal_step_context(primal_layers, cache_dequant=True):
                for _ in range(args.grad_accum):
                    x, y = _sample_from_pools(pools, stage_w, rng, args.batch_size, args.seq_len, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_final, pass_h = model.forward_hidden(x, return_pass_hiddens=True, checkpoint_mode="none")
                        y_flat = y.reshape(-1)
                        l_p2 = model._chunked_ce(h_final.reshape(-1, cfg.emb_dim), y_flat)
                        loss_ntp = pass_weights[-1] * l_p2
                        if len(pass_h) > 1 and pass_weights[0] > 0.0:
                            hp = pass_h[0].reshape(-1, cfg.d_model)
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
                        if lam > 0.0:
                            l_j, _ = jepa(h_final, h_pass1=pass_h[0], h_pre_coda=pass_h[-1])
                            loss_tot = loss_tot + lam * l_j
                        (loss_tot / args.grad_accum).backward()
                    ntp_val += float(loss_ntp.detach().item()) / args.grad_accum

            if not np.isfinite(ntp_val):
                nan_seen = True
                print(f"  [ABORT] Non-finite ntp_val at +{rel}", flush=True)
                break

            want_flip = rel in flip_steps
            st = _opt_step_with_breakdown(opt_p, want_flip=want_flip)
            torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
            jepa_opt.step()
            if jepa.use_ema:
                jepa.update_ema()

            if want_flip:
                flips_all_hist.append(st["flip_pct"])
                flips_loop_hist.append(st["flip_pct_loop"])
                flips_non_hist.append(st["flip_pct_nonloop"])
                print(
                    f"  [+{rel:3d}] ntp={ntp_val:.4f} lr={st['lr']:.2e} vg={st['vote_gain']:.2f} "
                    f"flip={st['flip_pct']:.2f}% (loop={st['flip_pct_loop']:.2f}% non={st['flip_pct_nonloop']:.2f}%)",
                    flush=True,
                )

            if rel == mid_step:
                eval_mid = run_eval(model, val_arr, math_arr, min(4, args.batch_size), args.seq_len, args.eval_batches, device)
                ws_mid = _compute_w_stats(primal_layers)
                eval_mid.update(ws_mid)
                print(
                    f"  [EVAL +{rel:3d}] val_p2={eval_mid['val_p2_ppl']:.3f} (Δ={eval_mid['val_loop_gain']:+.4f}) | "
                    f"math_p2={eval_mid['math_p2_ppl']:.3f} | rank={eval_mid.get('eff_rank',0):.2f} | w_max={ws_mid['w_max']:.2f}",
                    flush=True,
                )

        if not nan_seen:
            rebalanced = opt_p.rebalance_scales(rail_trigger=arm["rail_trigger"], grow_factor=arm["grow_factor"])
            eval_end = run_eval(model, val_arr, math_arr, min(4, args.batch_size), args.seq_len, args.eval_batches, device)
            ws_end = _compute_w_stats(primal_layers)
            eval_end.update(ws_end)
            torch.cuda.synchronize()
            dt = max(time.perf_counter() - t0, 1e-6)
            tps = (args.steps * toks_per_step) / dt
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            print(
                f"  [EVAL +{args.steps:3d}] val_p2={eval_end['val_p2_ppl']:.3f} (Δ={eval_end['val_loop_gain']:+.4f}) | "
                f"math_p2={eval_end['math_p2_ppl']:.3f} | rank={eval_end.get('eff_rank',0):.2f} | "
                f"w_max={ws_end['w_max']:.2f} rebal={rebalanced} | {tps:,.0f} tok/s | {peak_mb:.0f} MB",
                flush=True,
            )
        else:
            dt = max(time.perf_counter() - t0, 1e-6)
            tps = 0.0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        arm_rec = {
            **arm,
            "nan_seen": nan_seen,
            "elapsed_s": round(dt, 1),
            "tok_per_s": round(tps, 1),
            "peak_vram_mb": round(peak_mb, 1),
            "rebalanced_at_end": int(rebalanced),
            "flip_pct_mean": round(float(np.mean(flips_all_hist)), 3) if flips_all_hist else 0.0,
            "flip_pct_loop_mean": round(float(np.mean(flips_loop_hist)), 3) if flips_loop_hist else 0.0,
            "flip_pct_nonloop_mean": round(float(np.mean(flips_non_hist)), 3) if flips_non_hist else 0.0,
            "flip_samples": {
                "all": [round(x, 3) for x in flips_all_hist],
                "loop": [round(x, 3) for x in flips_loop_hist],
                "nonloop": [round(x, 3) for x in flips_non_hist],
            },
            "eval_mid": eval_mid,
            "eval_end": eval_end,
        }
        results["arms"].append(arm_rec)
        _write_json_atomic(results, out_path)

        del model, primal_layers, opt_p, jepa, jepa_opt
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n[DONE] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
