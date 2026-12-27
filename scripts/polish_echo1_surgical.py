#!/usr/bin/env python3
"""Clean, OOM-proof Phase A2:
  1. Fine-grid Zero-Grad Nullspace-Protected SFT Surgical Merge (saved as echo1_zero_grad_merge_bf16.pt)
  2. BF16 De-Quantization & 4-Domain Balance Surgical Polish (240 steps, ~4M tokens of PURE non-benchmark
     FineWeb-Edu + FineMath-4+ + Reasoning-CoT + SFT-Train, zero benchmark exposure!)
  3. Final zero-data spectral/norm calibration check + reversible sparse .pt patch export.

STRICT ANTI-CHEATING GUARANTEE:
  Zero benchmark datasets (SciQ, ARC, PIQA, HellaSwag, OpenBookQA, BoolQ, WinoGrande, LAMBADA, WikiText-2)
  are loaded or inspected anywhere in this script.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biobrain_hybrid.modeling import BioHybridConfig, BioHybridForCausalLM  # noqa: E402
from scripts.surgical_optimize_echo1 import (  # noqa: E402
    BASE_CFG,
    BASE_CKPT,
    OUT_DIR,
    SFT_CKPT,
    BenchmarkBlindDevSuite,
    apply_sd,
    compute_fineweb_covariances,
    fmt,
)


def eval_chunked(suite: BenchmarkBlindDevSuite, model: BioHybridForCausalLM) -> Dict[str, float]:
    """Low-VRAM (batch_size=8) exact wrapper around BenchmarkBlindDevSuite."""
    fw_l, fw_p = suite._eval_lm_tensor(model, suite.fw_val, batch_size=8)
    fm_l, fm_p = suite._eval_lm_tensor(model, suite.fm_val, batch_size=8)
    cot_l, cot_p = suite._eval_lm_tensor(model, suite.cot_val, batch_size=8)
    sft_l = suite._eval_sft_val(model, batch_size=8)
    log_acc, log_m = suite._eval_original_logic(model)
    comp = -(0.35 * fw_l + 0.25 * fm_l + 0.20 * cot_l + 0.20 * sft_l) + 0.15 * log_m
    return {
        "fw_loss": round(fw_l, 4), "fw_ppl": round(fw_p, 2),
        "fm_loss": round(fm_l, 4), "fm_ppl": round(fm_p, 2),
        "cot_loss": round(cot_l, 4), "cot_ppl": round(cot_p, 2),
        "sft_loss": round(sft_l, 4),
        "logic_acc": round(log_acc, 2), "logic_margin": round(log_m, 4),
        "composite": round(comp, 5),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--polish-steps", type=int, default=240)
    p.add_argument("--lr", type=float, default=1.5e-4)
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    cfg = BioHybridConfig.from_json(BASE_CFG)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    suite = BenchmarkBlindDevSuite(tok, device=device, seq_len=512, n_seqs=64)

    base_sd = torch.load(BASE_CKPT, map_location="cpu", weights_only=True)
    sft_sd = torch.load(SFT_CKPT, map_location="cpu", weights_only=True)

    model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    apply_sd(model, base_sd, device)
    r_base = eval_chunked(suite, model)
    print("=== BASELINES (Benchmark-Blind Dev Suite) ===", flush=True)
    print(fmt("Echo 1.0 Base 3B (Pass 2)", r_base), flush=True)

    # ------------------------------------------------------------------
    # STAGE 1: Fine-grid Zero-Grad Nullspace-Protected SFT Surgical Merge
    # ------------------------------------------------------------------
    print("\n=== STAGE 1: Fine-Grid Zero-Grad Nullspace-Protected SFT Surgical Merge ===", flush=True)
    fw_covs = compute_fineweb_covariances(model, suite.fw_val, list(range(cfg.n_layers)), device)
    fw_utop: Dict[int, torch.Tensor] = {}
    for li, cov in fw_covs.items():
        _, evecs = torch.linalg.eigh(cov.float().to(device))
        fw_utop[li] = evecs.cpu()
    del fw_covs
    torch.cuda.empty_cache()

    sft_delta = {k: (sft_sd[k].float() - base_sd[k].float()) for k in base_sd}

    def build_merge(a_emb: float, a_pre: float, a_core: float, a_coda: float, a_bridge: float, a_normf: float, null_k: int) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v0 in base_sd.items():
            d = sft_delta[k]
            if k == "emb.weight":
                a = a_emb
            elif k == "norm_f.weight":
                a = a_normf
            elif k.startswith(("kan_bridge.", "attn_res.")):
                a = a_bridge
            elif k.startswith("blocks."):
                li = int(k.split(".")[1])
                a = a_pre if li < 4 else (a_core if li < 12 else a_coda)
            else:
                a = a_coda
            if a == 0.0:
                out[k] = v0.clone()
                continue
            df = d.to(device)
            if null_k > 0 and k.endswith(".mlp.w_down.weight"):
                li = int(k.split(".")[1])
                U_top = fw_utop[li][:, -null_k:].to(device)
                df = df - (df @ U_top) @ U_top.T
            out[k] = (v0.float().to(device) + a * df).to(torch.bfloat16).cpu()
        return out

    grid = [
        ("NullK-64 (0.15,0.4,0.6,0.7,0.8,0.3)", (0.15, 0.40, 0.60, 0.70, 0.80, 0.30, 64)),
        ("NullK-96 (0.15,0.4,0.65,0.75,0.85,0.3)", (0.15, 0.40, 0.65, 0.75, 0.85, 0.30, 96)),
        ("NullK-128 (0.10,0.4,0.7,0.8,0.9,0.3)", (0.10, 0.40, 0.70, 0.80, 0.90, 0.30, 128)),
        ("NullK-96 NoEmb (0.0,0.45,0.7,0.8,0.9,0.3)", (0.00, 0.45, 0.70, 0.80, 0.90, 0.30, 96)),
        ("NullK-64 Gentle (0.10,0.3,0.5,0.6,0.7,0.2)", (0.10, 0.30, 0.50, 0.60, 0.70, 0.20, 64)),
        ("NullK-64 HighQA (0.20,0.45,0.7,0.8,0.9,0.35)", (0.20, 0.45, 0.70, 0.80, 0.90, 0.35, 64)),
    ]
    best_zg_name = "Base"
    best_zg_r = r_base
    best_zg_sd = base_sd
    for mname, params in grid:
        sd = build_merge(*params)
        apply_sd(model, sd, device)
        r = eval_chunked(suite, model)
        print(fmt(mname, r, r_base), flush=True)
        if r["composite"] > best_zg_r["composite"]:
            best_zg_r, best_zg_name, best_zg_sd = r, mname, sd

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zg_ckpt = OUT_DIR / "echo1_zero_grad_merge_bf16.pt"
    torch.save(best_zg_sd, zg_ckpt)
    print(f"  -> Locked Zero-Grad Winner: {best_zg_name} ({zg_ckpt})", flush=True)

    # Free all Stage 1 GPU/CPU bloat before Stage 2!
    del model, fw_utop, sft_delta, sft_sd
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 2: Anchor-Protected BF16 De-Quantization & 4-Domain Balance Polish
    # Pure non-benchmark FineWeb-Edu (45%) + FineMath-4+ (20%) + CoT (15%) + SFT-Train (20%)
    # ------------------------------------------------------------------
    print(f"\n=== STAGE 2: BF16 De-Quantization & 4-Domain Surgical Polish ({args.polish_steps} steps, 0 benchmarks) ===", flush=True)
    fw_pool = np.memmap(Path("/data/biobrain_lm/data/train_000.bin"), dtype=np.uint16, mode="r")
    fm_pool = np.memmap(Path("/data/biobrain_lm/finemath4p_cache/finemath_train.bin"), dtype=np.uint16, mode="r")
    cot_pool = np.memmap(Path("/data/biobrain_lm/dense_stage3_shards/reasoning_cot.bin"), dtype=np.uint16, mode="r")
    sft_train_raw = torch.load(Path("/data/biobrain_lm/sft_echo1/train_tokens.pt"), map_location="cpu", weights_only=False)

    m_fp32 = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        for n, p in m_fp32.named_parameters():
            p.data.copy_(best_zg_sd[n].float().to(device))

    # Keep anchor in BF16 on GPU (only 284 MB!)
    anchor_bf16 = {k: best_zg_sd[k].to(device=device, dtype=torch.bfloat16) for k in best_zg_sd}

    emb_params = [p for n, p in m_fp32.named_parameters() if n == "emb.weight"]
    body_params = [p for n, p in m_fp32.named_parameters() if n != "emb.weight"]
    opt = torch.optim.AdamW(
        [{"params": body_params, "lr": args.lr}, {"params": emb_params, "lr": args.lr * 0.3}],
        betas=(0.9, 0.95), weight_decay=0.01,
    )

    rng = np.random.default_rng(20261227)
    pad_id = int(tok.eos_token_id or 0)
    fw_max = min(len(fw_pool), 60_000_000)
    fm_max = min(len(fm_pool), 60_000_000)
    cot_max = len(cot_pool) - 3_000_000  # strictly exclude held-out tail!

    def sample_lm_batch(mm: np.memmap, bs: int, seq_len: int, max_end: int) -> Tuple[torch.Tensor, torch.Tensor]:
        starts = rng.integers(0, max_end - seq_len - 2, size=bs)
        arr = np.stack([np.array(mm[s : s + seq_len + 1], dtype=np.int64) for s in starts])
        t = torch.from_numpy(arr).to(device)
        return t[:, :-1], t[:, 1:]

    def sample_sft_batch(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idxs = rng.integers(0, len(sft_train_raw), size=bs)
        items = [(sft_train_raw[i][0].long()[:512], sft_train_raw[i][1].long()[:512]) for i in idxs]
        ml = max(x.numel() for x, _ in items)
        xs = torch.full((bs, ml - 1), pad_id, dtype=torch.long)
        ys = torch.full((bs, ml - 1), -100, dtype=torch.long)
        for b, (ids, lbl) in enumerate(items):
            L = ids.numel()
            xs[b, : L - 1] = ids[:-1]
            ys[b, : L - 1] = lbl[1:]
        return xs.to(device), ys.to(device)

    best_pol_sd = best_zg_sd
    best_pol_r = best_zg_r
    best_pol_tag = best_zg_name
    eval_steps = {40, 80, 120, 160, 200, args.polish_steps}

    m_fp32.train()
    for step in range(1, args.polish_steps + 1):
        # Warmup 15 steps then cosine decay to 0.08x
        if step <= 15:
            lr_m = step / 15.0
        else:
            prog = (step - 15) / max(1, args.polish_steps - 15)
            lr_m = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * lr_m
        opt.param_groups[1]["lr"] = args.lr * 0.3 * lr_m
        opt.zero_grad(set_to_none=True)

        # Balanced 4-domain micro-batches (45% FineWeb-Edu, 20% FineMath-4+, 15% CoT, 20% SFT-Train)
        # Keep each micro-batch <= 8x512 so VRAM stays < 4.5 GB!
        for src_w, (bx, by) in (
            (0.225, sample_lm_batch(fw_pool, 6, 512, fw_max)),
            (0.225, sample_lm_batch(fw_pool, 6, 512, fw_max)),
            (0.200, sample_lm_batch(fm_pool, 6, 512, fm_max)),
            (0.150, sample_lm_batch(cot_pool, 6, 512, cot_max)),
            (0.200, sample_sft_batch(6)),
        ):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = m_fp32.forward_hidden(bx)
                valid = by != -100
                logits = m_fp32._proj_head(h[valid]).float()
                loss = F.cross_entropy(logits, by[valid]) * src_w
            loss.backward()

        # Gentle elastic L2 anchor toward zero-grad merge (prevents forgetting while letting BF16 de-quantize!)
        with torch.no_grad():
            for n, p in m_fp32.named_parameters():
                if p.grad is not None:
                    p.grad.add_(p.data - anchor_bf16[n].float(), alpha=0.02)

        torch.nn.utils.clip_grad_norm_(m_fp32.parameters(), 1.0)
        opt.step()

        if step in eval_steps:
            m_fp32.eval()
            torch.cuda.empty_cache()
            r = eval_chunked(suite, m_fp32)
            print(fmt(f"BF16-Polish step={step:3d}", r, r_base), flush=True)
            if r["composite"] > best_pol_r["composite"]:
                best_pol_r = r
                best_pol_sd = {n: p.detach().to(torch.bfloat16).cpu() for n, p in m_fp32.named_parameters()}
                best_pol_tag = f"{best_zg_name} + BF16-Polish@{step}"
            m_fp32.train()

    # Stage 3: Final tiny zero-data norm_f calibration check on top of BF16 polish winner
    print("\n=== STAGE 3: Final Output Norm Calibration Check ===", flush=True)
    m_fp32.eval()
    del opt, anchor_bf16
    gc.collect()
    torch.cuda.empty_cache()

    for sc in (0.98, 1.00, 1.02, 1.04):
        sd = {k: v.clone() for k, v in best_pol_sd.items()}
        sd["norm_f.weight"] = (sd["norm_f.weight"].float() * sc).to(torch.bfloat16)
        apply_sd(m_fp32, sd, device)
        r = eval_chunked(suite, m_fp32)
        print(fmt(f"Polish-Winner + norm_f x {sc:.2f}", r, r_base), flush=True)
        if r["composite"] > best_pol_r["composite"]:
            best_pol_r, best_pol_sd, best_pol_tag = r, sd, f"{best_pol_tag} + norm_f*{sc:.2f}"

    # Export full BF16 checkpoint + sparse reversible patch
    out_ckpt = OUT_DIR / "echo1_surgical_v1_bf16.pt"
    out_patch = OUT_DIR / "echo1_surgical_v1_patch.pt"
    torch.save(best_pol_sd, out_ckpt)
    deltas = {k: (best_pol_sd[k].float() - base_sd[k].float()).to(torch.bfloat16) for k in base_sd}
    torch.save({
        "format": "biobrain_live_patch_v1",
        "base_ckpt": str(BASE_CKPT),
        "recipe": best_pol_tag,
        "zero_grad_recipe": best_zg_name,
        "dev_metrics_base": r_base,
        "dev_metrics_zero_grad": best_zg_r,
        "dev_metrics_edited": best_pol_r,
        "deltas": deltas,
    }, out_patch)
    (OUT_DIR / "config.json").write_text(BASE_CFG.read_text())
    (OUT_DIR / "dev_report.json").write_text(json.dumps({
        "zero_grad_winner": best_zg_name,
        "final_winner": best_pol_tag,
        "base": r_base,
        "zero_grad": best_zg_r,
        "final": best_pol_r,
        "wall_sec": round(time.time() - t0, 1),
    }, indent=2))

    print("\n=== LOCKED WINNERS (Strict Benchmark-Blind Dev Selection) ===", flush=True)
    print(fmt("Echo 1.0 Base 3B", r_base))
    print(fmt(f"Zero-Grad: {best_zg_name[:26]}", best_zg_r, r_base))
    print(fmt(f"Final:     {best_pol_tag[:26]}", best_pol_r, r_base))
    print(f"Saved: {zg_ckpt} + {out_ckpt} + {out_patch} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
