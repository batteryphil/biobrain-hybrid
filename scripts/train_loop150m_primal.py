#!/usr/bin/env python3
"""Production 3-Stage Ultra-Dense Curriculum Trainer for BioBrain-Hybrid Loop-150M.

Uses verified:
  - BioBrain-Hybrid loop_150m (148.7M params, 4P + 8Lx2 + 4C = 24 eff. layers, 6 KB/tok KV)
  - Shadowless PRIMAL P3_G32 vote casting (B=6, T=1024, ga=4 = 24,576 tok/step, ~11,400 tok/s)
  - Delayed Gentle VICReg JEPA (horizons=(4,8), lam=0.025, start=1500, warmup=1000, anneal=0.15)
  - Periodic rail rebalancing (every 500 steps), atomic resume checkpoints, strict BF16 exports.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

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
    export_bf16_state_dict,
    primal_step_context,
)
from biobrain_hybrid.primal_q8_ops import (
    PrimalQ8LoopOptimizer,
    convert_to_primal_q8,
    export_q8_bf16_state_dict,
)


def _extract_p3_fp32_state_dict(cfg: BioHybridConfig, p3_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Dequantize a P3 checkpoint state_dict into exact FP32 BioHybrid weights on CPU."""
    from biobrain_hybrid.primal_ops import PrimeP3Linear

    tmp = BioHybridForCausalLM(cfg).float().cpu()
    convert_to_primal_p3(tmp, fp8_scope="none", single_pass_vote=False, cache_loop_dequant=True)
    tmp.load_state_dict(p3_sd)

    out: Dict[str, torch.Tensor] = {}
    p3_mods = {name: mod for name, mod in tmp.named_modules() if isinstance(mod, PrimeP3Linear)}
    skip_pfxs = tuple(f"{p}." for p in p3_mods)
    for k, v in tmp.state_dict().items():
        if any(k.startswith(sp) for sp in skip_pfxs):
            continue
        out[k] = v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu()

    with torch.no_grad():
        for name, mod in p3_mods.items():
            d_eff = (mod.d_scale_unit * mod.d_mul.detach()).to(torch.float32)
            qg = mod.q_idx.view(mod.out_features, mod.in_features // 32, 32).long()
            out[f"{name}.weight"] = (mod.lut[qg] * d_eff.unsqueeze(-1)).reshape(mod.out_features, mod.in_features).float().cpu()
            if mod.bias is not None:
                out[f"{name}.bias"] = mod.bias.detach().float().cpu()
    return out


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


def _jepa_lambda_at(
    step: int, total_steps: int, lam_max: float, start_step: int, warmup: int, anneal_frac: float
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


def _atomic_save(obj: Dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def run_eval(
    model: BioHybridForCausalLM,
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
        p1_sum, p2_sum = 0.0, 0.0
        eff_sum, cos_sum = 0.0, 0.0
        n_rep = 0
        for bi in range(n_batches):
            max_start = len(arr) - seq_len - 1
            starts = rng.integers(0, max_start, size=batch_size)
            rows = np.stack([np.asarray(arr[s : s + seq_len + 1], dtype=np.int64) for s in starts], axis=0)
            t = torch.from_numpy(rows).to(device, non_blocking=True)
            x, y = t[:, :-1], t[:, 1:]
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
                    n_rep += 1
        p1 = p1_sum / n_batches
        p2 = p2_sum / n_batches
        out = {
            f"{prefix}_p1_loss": round(p1, 4),
            f"{prefix}_p2_loss": round(p2, 4),
            f"{prefix}_p2_ppl": round(float(math.exp(min(20.0, p2))), 3),
            f"{prefix}_loop_gain": round(p1 - p2, 4),
        }
        if prefix == "val" and n_rep > 0:
            out["eff_rank"] = round(eff_sum / n_rep, 2)
            out["cos_offdiag"] = round(cos_sum / n_rep, 4)
        return out

    res = {}
    res.update(_eval_one(val_arr, "val", 12345))
    res.update(_eval_one(math_arr, "math", 54321))
    model.train()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="BioBrain-Hybrid Loop-150M 3-Stage PRIMAL+JEPA Trainer")
    p.add_argument("--preset", type=str, default="loop_150m")
    p.add_argument("--out-dir", type=str, default="/data/biobrain_lm/runs/loop_150m_3b")
    p.add_argument("--steps", type=int, default=122070, help="122,070 * 24,576 = 3.00B tokens")
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-max", type=float, default=1.5e-3)
    p.add_argument("--lr-min", type=float, default=1.5e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--vote-gain-max", type=float, default=1.0)
    p.add_argument("--vote-gain-min", type=float, default=0.60)
    p.add_argument("--vg-decay-start-frac", type=float, default=0.75)
    p.add_argument("--aux-subsample", type=float, default=0.125)
    p.add_argument("--jepa-lambda", type=float, default=0.025)
    p.add_argument("--jepa-mode", type=str, default="vicreg")
    p.add_argument("--jepa-start-step", type=int, default=1500)
    p.add_argument("--jepa-warmup", type=int, default=1000)
    p.add_argument("--jepa-anneal-frac", type=float, default=0.15)
    p.add_argument("--rebalance-every", type=int, default=2500)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--milestone-toks", type=str, default="1000000000,2000000000,3000000000")
    p.add_argument("--val-bin", type=str, default="/data/biobrain_lm/data/val.bin")
    p.add_argument("--math-val-bin", type=str, default="/data/biobrain_lm/finemath4p_cache/finemath_val.bin")
    p.add_argument("--mem-fraction", type=float, default=0.92)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--primal-mode", type=str, default="p3", choices=["p3", "q8"])
    p.add_argument("--upgrade-from-p3", type=str, default=None)
    p.add_argument("--q8-threshold-start", type=int, default=12)
    p.add_argument("--q8-threshold-end", type=int, default=18)
    p.add_argument("--q8-decay-start", type=float, default=0.90)
    p.add_argument("--q8-decay-end", type=float, default=0.96)
    p.add_argument("--q8-discrete-wd", type=float, default=0.02)
    p.add_argument("--q8-cooldown-frac", type=float, default=0.20)
    p.add_argument("--q8-rail-trigger", type=int, default=122)
    p.add_argument("--q8-grow-factor", type=float, default=1.15)
    p.add_argument(
        "--q8-loop-gain-exp",
        type=float,
        default=1.0,
        help="Exponent on loop_passes divisor for Q8 vote_gain (1.0=linear, 0.5=sqrt)",
    )
    p.add_argument(
        "--q8-max-d",
        type=float,
        default=0.50,
        help="Hard ceiling on Q8 block scale d in rebalance_scales (0 disables)",
    )
    args = p.parse_args()

    assert torch.cuda.is_available(), "ROCm GPU required"
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all curriculum pools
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

    cfg = BioHybridConfig.from_preset(args.preset)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    cfg.to_json(out_dir / "config.json")

    model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.float32)
    base_params = model.count_params()
    kv_kb = round(model.kv_cache_bytes_per_tok_bf16() / 1024.0, 2)
    use_q8 = args.primal_mode == "q8"
    export_fn = export_q8_bf16_state_dict if use_q8 else export_bf16_state_dict
    latest_path = out_dir / ("latest_primal_q8.pt" if use_q8 else "latest_primal.pt")

    upgrade_ck: Optional[Dict] = None
    if use_q8 and args.upgrade_from_p3 and (not (args.resume and latest_path.exists())):
        up_path = Path(args.upgrade_from_p3)
        assert up_path.exists(), f"--upgrade-from-p3 not found: {up_path}"
        upgrade_ck = torch.load(up_path, map_location="cpu", weights_only=False)
        fp32_sd = _extract_p3_fp32_state_dict(cfg, upgrade_ck["model"])
        model.load_state_dict(fp32_sd, strict=True)
        del fp32_sd

    if use_q8:
        primal_layers = convert_to_primal_q8(model, headroom=1.05, cache_loop_dequant=True, scale_aware_votes=True)
        opt_p = PrimalQ8LoopOptimizer(
            model,
            primal_layers,
            lr_max=args.lr_max,
            lr_min=args.lr_min,
            vote_gain_start=args.vote_gain_max,
            vote_gain_end=args.vote_gain_min,
            threshold_start=args.q8_threshold_start,
            threshold_end=args.q8_threshold_end,
            decay_start=args.q8_decay_start,
            decay_end=args.q8_decay_end,
            discrete_wd=args.q8_discrete_wd,
            warmup_steps=args.warmup,
            total_steps=args.steps,
            cooldown_frac=args.q8_cooldown_frac,
            grad_accum=args.grad_accum,
            loop_gain_exp=args.q8_loop_gain_exp,
        )
    else:
        primal_layers = convert_to_primal_p3(
            model, fp8_scope="none", single_pass_vote=False, cache_loop_dequant=True, vote_gain=args.vote_gain_max
        )
        opt_p = PrimalLoopOptimizer(
            model,
            primal_layers,
            lr_max=args.lr_max,
            lr_min=args.lr_min,
            vote_gain_max=args.vote_gain_max,
            vote_gain_min=args.vote_gain_min,
            vg_decay_start_frac=args.vg_decay_start_frac,
            warmup_steps=args.warmup,
            total_steps=args.steps,
        )

    jepa: Optional[HybridJEPAPredictor] = None
    jepa_opt: Optional[torch.optim.AdamW] = None
    if args.jepa_lambda > 0.0:
        jcfg = JEPAConfig(
            mode=args.jepa_mode,
            horizons=(4, 8),
            proj_dim=256,
            n_anchors=512,
            temperature=0.07,
            ema_decay=0.995,
            tap="post_coda",
        )
        jepa = HybridJEPAPredictor(cfg.d_model, jcfg).to(device=device, dtype=torch.float32)
        jepa_opt = torch.optim.AdamW(jepa.parameters(), lr=args.lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    pass_weights = (0.15, 0.85) if cfg.loop_passes == 2 else (0.05, 0.15, 0.80)
    stride = max(1, int(round(1.0 / max(args.aux_subsample, 1e-4)))) if args.aux_subsample < 1.0 else 1
    milestones = sorted({int(x.strip()) for x in args.milestone_toks.split(",") if x.strip()})
    saved_milestones = set()

    run_meta = {
        "args": vars(args),
        "params": base_params,
        "kv_cache_kb_per_tok": kv_kb,
        "primal_memory": {k: round(v, 3) for k, v in opt_p.memory_report().items()},
        "pools": pool_summary,
        "toks_per_step": toks_per_step,
        "total_target_tokens": args.steps * toks_per_step,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    print(f"[Init] {args.preset} | params={run_meta['params']['total']/1e6:.2f}M | kv={run_meta['kv_cache_kb_per_tok']} KB/tok | pools={pool_summary}", flush=True)
    print(f"[Init] Target={args.steps:,} steps = {args.steps * toks_per_step / 1e9:.3f}B tokens | PRIMAL mem={run_meta['primal_memory']['total_est_mb']:.1f} MB", flush=True)

    def _upcast_opt_fp32(opt_sd: Dict) -> Dict:
        for st in opt_sd.get("state", {}).values():
            for k, v in list(st.items()):
                if torch.is_tensor(v) and v.is_floating_point() and v.dtype != torch.float32:
                    st[k] = v.float()
        return opt_sd

    start_step = 0
    best_ppl = float("inf")
    rng = np.random.default_rng(args.seed)
    if args.resume and latest_path.exists():
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt_p.aux_opt.load_state_dict(_upcast_opt_fp32(ck["aux_opt"]))
        opt_p.step_count = int(ck["step"])
        start_step = int(ck["step"])
        best_ppl = float(ck.get("best_ppl", float("inf")))
        saved_milestones = set(ck.get("saved_milestones", []))
        if jepa is not None and ck.get("jepa") is not None:
            jepa.load_state_dict(ck["jepa"])
            jepa_opt.load_state_dict(_upcast_opt_fp32(ck["jepa_opt"]))
        if "np_rng_state" in ck:
            rng.bit_generator.state = ck["np_rng_state"]
        if use_q8:
            opt_p._apply_schedule(start_step)
        print(f"[Resume] ({args.primal_mode}) step={start_step:,}/{args.steps:,} | best_ppl={best_ppl:.3f} | milestones={sorted(saved_milestones)}", flush=True)
    elif upgrade_ck is not None:
        opt_p.step_count = int(upgrade_ck["step"])
        start_step = int(upgrade_ck["step"])
        best_ppl = float(upgrade_ck.get("best_ppl", float("inf")))
        saved_milestones = set(upgrade_ck.get("saved_milestones", []))
        if jepa is not None and upgrade_ck.get("jepa") is not None:
            jepa.load_state_dict(upgrade_ck["jepa"])
            jepa_opt.load_state_dict(_upcast_opt_fp32(upgrade_ck["jepa_opt"]))
        if "np_rng_state" in upgrade_ck:
            rng.bit_generator.state = upgrade_ck["np_rng_state"]
        opt_p._apply_schedule(start_step)
        del upgrade_ck
        body_m = sum(m.q.numel() for m in primal_layers) / 1e6
        print(f"[Upgrade P3->Q8] step={start_step:,}/{args.steps:,} | best_ppl={best_ppl:.3f} | body={body_m:.2f}M in V3_Q8_0 (2.06 B/param, 256 levels)", flush=True)
    assert model.norm_f.weight.dtype == torch.float32 and model.emb.weight.dtype == torch.float32
    aux_fp32 = sum(p.numel() for p in model.parameters() if p.dtype == torch.float32)
    body_desc = "V3_Q8_0 PRIMAL" if use_q8 else "3-bit PRIMAL"
    print(f"[Dtype] aux_fp32_params={aux_fp32/1e6:.2f}M (emb/norm/kan/attn_res in FP32 master, body in {body_desc})", flush=True)

    metrics_path = out_dir / "metrics.jsonl"
    t_run = time.perf_counter()
    tok_since_t = 0
    last_stage = None
    last_p1 = 0.0
    last_p2 = 0.0
    last_jepa = 0.0
    last_ntp = 0.0
    last_flip = 0.0

    for step in range(start_step, args.steps):
        model.train()
        prog = float(step) / float(max(1, args.steps))
        stage_name, stage_w = _stage_and_weights(prog)
        if stage_name != last_stage:
            last_stage = stage_name
            print(f"[Stage] step={step:,} ({step*toks_per_step/1e9:.3f}B tok) -> {stage_name} weights={stage_w}", flush=True)

        lam = _jepa_lambda_at(step, args.steps, args.jepa_lambda, args.jepa_start_step, args.jepa_warmup, args.jepa_anneal_frac)
        opt_p.zero_grad()
        if jepa_opt is not None:
            lr_now, _ = opt_p._schedule(opt_p.step_count)
            for pg in jepa_opt.param_groups:
                pg["lr"] = lr_now
            jepa_opt.zero_grad(set_to_none=True)

        ntp_val, jepa_val, p1_val, p2_val = 0.0, 0.0, 0.0, 0.0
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
                        p1_val += float(l_p1.detach().item()) / args.grad_accum
                    p2_val += float(l_p2.detach().item()) / args.grad_accum
                    loss_tot = loss_ntp
                    if jepa is not None and lam > 0.0:
                        l_j, ji = jepa(h_final, h_pass1=pass_h[0], h_pre_coda=pass_h[-1])
                        loss_tot = loss_tot + lam * l_j
                        jepa_val += ji.get("jepa_total_loss", 0.0) / args.grad_accum
                    (loss_tot / args.grad_accum).backward()
                ntp_val += float(loss_ntp.detach().item()) / args.grad_accum

        cur = step + 1
        want_log = (cur == start_step + 1) or (cur % args.log_every == 0) or (cur == args.steps)
        st = opt_p.step(return_flip_pct=want_log)
        if jepa_opt is not None and jepa is not None:
            torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
            jepa_opt.step()
            if jepa.use_ema:
                jepa.update_ema()

        if args.rebalance_every > 0 and cur % args.rebalance_every == 0:
            if use_q8:
                rebal = opt_p.rebalance_scales(
                    rail_trigger=args.q8_rail_trigger,
                    grow_factor=args.q8_grow_factor,
                    max_d=args.q8_max_d,
                )
            else:
                rebal = sum(m.rebalance_rails() for m in primal_layers)
            if rebal > 0:
                print(f"  [Rails] step={cur:,} rebalanced={rebal}", flush=True)

        tok_since_t += toks_per_step
        last_ntp, last_p1, last_p2, last_jepa = ntp_val, p1_val, p2_val, jepa_val
        if want_log:
            last_flip = st.get("flip_pct", last_flip)
            torch.cuda.synchronize()
            dt = max(time.perf_counter() - t_run, 1e-6)
            tps = tok_since_t / dt
            eta_h = ((args.steps - cur) * toks_per_step / max(tps, 1.0)) / 3600.0
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            print(
                f"step {cur:6d}/{args.steps} ({cur*toks_per_step/1e6:7.1f}M) | {stage_name:19s} | "
                f"ntp={last_ntp:.4f} (p1={last_p1:.3f} p2={last_p2:.3f}) | jepa={last_jepa:.3f} (λ={lam:.4f}) | "
                f"lr={st['lr']:.2e} vg={st['vote_gain']:.2f} flip={last_flip:.2f}% | "
                f"{tps:,.0f} tok/s | ETA={eta_h:.1f}h | {vram_mb:.0f} MB",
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
                "ntp_train": round(last_ntp, 4),
                "jepa_train": round(last_jepa, 4),
                "jepa_lambda": round(lam, 5),
                "flip_pct": round(last_flip, 3),
                **ev,
            }
            with open(metrics_path, "a") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"  [EVAL @{cur:6d} | {toks_done/1e9:.3f}B] val_p2={ev['val_p2_ppl']:.2f} (p1={ev['val_p1_loss']:.4f} p2={ev['val_p2_loss']:.4f} Δ={ev['val_loop_gain']:+.4f}) | "
                f"math_p2={ev['math_p2_ppl']:.2f} | rank={ev.get('eff_rank',0):.1f} cos={ev.get('cos_offdiag',0):.3f}",
                flush=True,
            )
            if ev["val_p2_ppl"] < best_ppl:
                best_ppl = ev["val_p2_ppl"]
                _atomic_save(export_fn(model), out_dir / "best_bf16.pt")
                print(f"  [BEST] Updated best_bf16.pt (val_p2_ppl={best_ppl:.2f})", flush=True)

            for ms in need_ms:
                label = f"{ms/1e9:.0f}B" if ms % 1_000_000_000 == 0 else f"{ms/1e6:.0f}M"
                ms_path = out_dir / f"ckpt_{label}_bf16.pt"
                _atomic_save(export_fn(model), ms_path)
                saved_milestones.add(ms)
                print(f"  [MILESTONE] Saved {ms_path.name}", flush=True)

            ck = {
                "step": cur,
                "best_ppl": best_ppl,
                "saved_milestones": list(saved_milestones),
                "model": model.state_dict(),
                "aux_opt": opt_p.aux_opt.state_dict(),
                "jepa": jepa.state_dict() if jepa is not None else None,
                "jepa_opt": jepa_opt.state_dict() if jepa_opt is not None else None,
                "np_rng_state": rng.bit_generator.state,
            }
            _atomic_save(ck, latest_path)

    _atomic_save(export_fn(model), out_dir / "final_3B_bf16.pt")
    print(f"[DONE] Saved final_3B_bf16.pt | best_val_p2_ppl={best_ppl:.2f}", flush=True)


if __name__ == "__main__":
    main()
