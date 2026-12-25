#!/usr/bin/env python3
"""Exact function-preserving RMSNorm <-> Q8 projection gauge rescale + equivalence gate.

Fixes exponential one-way scale runaway in DualTimescaleSwiGLU (norm shrinks, Q8 d grows)
by multiplying norm.weight by c and dividing proj.d by c (plus matching AdamW m/v rescale),
then verifying held-out val/math PPL equivalence before atomically saving --out-ckpt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM
from biobrain_hybrid.primal_q8_ops import PrimalQ8LoopOptimizer, convert_to_primal_q8
from train_loop150m_primal import _atomic_save, run_eval

# Exact gauge pairs: (block_idx, norm_attr, proj_attr, scale_factor c)
RESCALE_PAIRS: List[Tuple[int, str, str, float]] = [
    (14, "norm_a", "w_gate", 25.0),
    (14, "norm_b", "w_up", 4.65),
    (7, "norm_a", "w_gate", 25.0),
    (7, "norm_b", "w_up", 10.85),
    (5, "norm_b", "w_up", 3.80),
]


def _upcast_opt_fp32(opt_sd: Dict) -> Dict:
    for st in opt_sd.get("state", {}).values():
        for k, v in list(st.items()):
            if torch.is_tensor(v) and v.is_floating_point() and v.dtype != torch.float32:
                st[k] = v.float()
    return opt_sd


@torch.no_grad()
def _check_all_finite(model: BioHybridForCausalLM) -> None:
    bad = []
    for k, v in model.state_dict().items():
        if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all():
            bad.append(k)
    if bad:
        raise RuntimeError(f"Non-finite tensors detected: {bad}")


@torch.no_grad()
def _print_pair_stats(model: BioHybridForCausalLM, tag: str) -> None:
    print(f"\n=== {tag} ===", flush=True)
    for blk, norm_name, proj_name, _ in RESCALE_PAIRS:
        mlp = model.blocks[blk].mlp
        nw = getattr(mlp, norm_name).weight.float()
        proj = getattr(mlp, proj_name)
        d = proj.d.float()
        q = proj.q.float().view(*d.shape, 32)
        w_max = float((q * d.unsqueeze(-1)).abs().max().item())
        n_rms = float(nw.pow(2).mean().sqrt().item())
        print(
            f"  b{blk:02d}.{norm_name:<6s} <-> {proj_name:<6s} | "
            f"norm_rms={n_rms:7.4f} | d_min={float(d.min()):.6f} d_max={float(d.max()):9.5f} | w_max={w_max:10.2f}",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Function-preserving RMSNorm <-> Q8 projection gauge rescale")
    p.add_argument("--in-ckpt", type=str, required=True)
    p.add_argument("--out-ckpt", type=str, required=True)
    p.add_argument("--preset", type=str, default="loop_150m")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--val-bin", type=str, default="/data/biobrain_lm/data/val.bin")
    p.add_argument("--math-val-bin", type=str, default="/data/biobrain_lm/finemath4p_cache/finemath_val.bin")
    p.add_argument("--verify-gpu", action="store_true")
    p.add_argument("--max-val-ppl-diff", type=float, default=0.05)
    p.add_argument("--max-math-ppl-diff", type=float, default=0.02)
    args = p.parse_args()

    device = torch.device("cuda" if (args.verify_gpu and torch.cuda.is_available()) else "cpu")
    if args.verify_gpu:
        assert device.type == "cuda", "--verify-gpu requires CUDA/ROCm GPU"

    in_path = Path(args.in_ckpt)
    out_path = Path(args.out_ckpt)
    assert in_path.exists(), f"Missing --in-ckpt: {in_path}"

    print(f"[Load] {in_path} (device={device})", flush=True)
    ck = torch.load(in_path, map_location=device, weights_only=False)
    step = int(ck["step"])
    print(f"[Load] step={step:,} best_ppl={ck.get('best_ppl')} milestones={ck.get('saved_milestones')}", flush=True)

    cfg = BioHybridConfig.from_preset(args.preset)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.float32)
    primal_layers = convert_to_primal_q8(model, headroom=1.05, cache_loop_dequant=True, scale_aware_votes=True)
    opt_p = PrimalQ8LoopOptimizer(
        model,
        primal_layers,
        lr_max=1e-3,
        lr_min=1e-4,
        grad_accum=4,
    )
    model.load_state_dict(ck["model"])
    opt_p.aux_opt.load_state_dict(_upcast_opt_fp32(ck["aux_opt"]))
    opt_p.step_count = step
    _check_all_finite(model)
    _print_pair_stats(model, "BEFORE GAUGE RESCALE")

    val_arr = math_arr = None
    ev_before = None
    if args.verify_gpu:
        val_arr = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
        math_arr = np.memmap(args.math_val_bin, dtype=np.uint16, mode="r")
        ev_before = run_eval(model, val_arr, math_arr, 4, args.seq_len, args.eval_batches, device)
        print(
            f"\n[EVAL BEFORE] val_p2_ppl={ev_before['val_p2_ppl']:.4f} (Δ={ev_before['val_loop_gain']:+.4f}) | "
            f"math_p2_ppl={ev_before['math_p2_ppl']:.4f} | rank={ev_before.get('eff_rank',0):.2f} cos={ev_before.get('cos_offdiag',0):.4f}",
            flush=True,
        )

    # Apply exact norm *= c, d /= c, AdamW m /= c, v /= c^2
    with torch.no_grad():
        for blk, norm_name, proj_name, c in RESCALE_PAIRS:
            mlp = model.blocks[blk].mlp
            n_param = getattr(mlp, norm_name).weight
            proj = getattr(mlp, proj_name)
            c_f = float(c)

            n_param.data.mul_(c_f)
            new_d = (proj.d.float() / c_f).clamp(min=1e-5).to(torch.float16)
            assert (new_d > 0).all(), f"Underflowed d in b{blk}.{proj_name}"
            assert torch.isfinite(new_d).all(), f"Non-finite d in b{blk}.{proj_name}"
            proj.d.copy_(new_d)

            st = opt_p.aux_opt.state.get(n_param)
            if st is not None:
                if "exp_avg" in st and torch.is_tensor(st["exp_avg"]):
                    st["exp_avg"].div_(c_f)
                if "exp_avg_sq" in st and torch.is_tensor(st["exp_avg_sq"]):
                    st["exp_avg_sq"].div_(c_f * c_f)

    _check_all_finite(model)
    _print_pair_stats(model, "AFTER GAUGE RESCALE")

    if args.verify_gpu:
        ev_after = run_eval(model, val_arr, math_arr, 4, args.seq_len, args.eval_batches, device)
        d_val = abs(ev_after["val_p2_ppl"] - ev_before["val_p2_ppl"])
        d_math = abs(ev_after["math_p2_ppl"] - ev_before["math_p2_ppl"])
        print(
            f"\n[EVAL AFTER ] val_p2_ppl={ev_after['val_p2_ppl']:.4f} (Δ={ev_after['val_loop_gain']:+.4f}) | "
            f"math_p2_ppl={ev_after['math_p2_ppl']:.4f} | rank={ev_after.get('eff_rank',0):.2f} cos={ev_after.get('cos_offdiag',0):.4f}",
            flush=True,
        )
        print(
            f"[EQ CHECK   ] |Δval_p2_ppl|={d_val:.4f} (limit {args.max_val_ppl_diff:.4f}) | "
            f"|Δmath_p2_ppl|={d_math:.4f} (limit {args.max_math_ppl_diff:.4f})",
            flush=True,
        )
        if d_val >= args.max_val_ppl_diff or d_math >= args.max_math_ppl_diff:
            raise RuntimeError(
                f"Equivalence gate FAILED! Δval={d_val:.4f} Δmath={d_math:.4f}. Not overwriting {out_path}."
            )
        print("[EQ CHECK   ] PASSED!", flush=True)

    ck["model"] = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in model.state_dict().items()}
    # Move aux_opt state cleanly to CPU while preserving exact keys/dtypes
    aux_sd = opt_p.aux_opt.state_dict()
    for pid, st in aux_sd.get("state", {}).items():
        for sk, sv in list(st.items()):
            if torch.is_tensor(sv):
                st[sk] = sv.detach().cpu()
    ck["aux_opt"] = aux_sd
    _atomic_save(ck, out_path)
    print(f"\n[SAVED] {out_path} (step={ck['step']:,}, best_ppl={ck.get('best_ppl')})", flush=True)


if __name__ == "__main__":
    main()
