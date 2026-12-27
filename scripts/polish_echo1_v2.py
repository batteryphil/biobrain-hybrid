#!/usr/bin/env python3
"""Stage 2B: Shock-free Low-LR BF16 De-Quantization & 4-Domain Balance Polish (echo1_surgical_v2).

Starts cleanly from the locked Zero-Grad FineWeb-Nullspace SFT Surgical Merge (echo1_zero_grad_merge_bf16.pt),
uses gentle shock-free LR (4.5e-5 -> 4e-6 cosine) with zero anchor drag across 300 steps (~5.5M tokens)
of PURE non-benchmark data:
  - 50% FineWeb-Edu train_000..003 (general world knowledge & science/history prose)
  - 20% FineMath-4+ train (quantitative & mathematical reasoning)
  - 15% Reasoning-CoT front slice (step-by-step Olympiad/Stratos/OpenR1 deduction; tail held out)
  - 15% SFT-Echo1 train (Magpie QA, GSM8K train, Python code, rewrite/summarize; ZERO benchmark overlap)

STRICT ANTI-CHEATING GUARANTEE:
  Zero benchmark datasets (SciQ, ARC, PIQA, HellaSwag, OpenBookQA, BoolQ, WinoGrande, LAMBADA, WikiText-2)
  are loaded, inspected, or used anywhere in this script.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biobrain_hybrid.modeling import BioHybridConfig, BioHybridForCausalLM  # noqa: E402
from scripts.polish_echo1_surgical import eval_chunked  # noqa: E402
from scripts.surgical_optimize_echo1 import (  # noqa: E402
    BASE_CFG,
    BASE_CKPT,
    OUT_DIR,
    BenchmarkBlindDevSuite,
    apply_sd,
    fmt,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=4.5e-5)
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    cfg = BioHybridConfig.from_json(BASE_CFG)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    suite = BenchmarkBlindDevSuite(tok, device=device, seq_len=512, n_seqs=64)

    base_sd = torch.load(BASE_CKPT, map_location="cpu", weights_only=True)
    zg_ckpt = OUT_DIR / "echo1_zero_grad_merge_bf16.pt"
    zg_sd = torch.load(zg_ckpt, map_location="cpu", weights_only=True)

    # Load multiple FineWeb-Edu shards for rich broad world knowledge diversity
    fw_shards = [
        np.memmap(Path(f"/data/biobrain_lm/data/train_{i:03d}.bin"), dtype=np.uint16, mode="r")
        for i in range(4)
        if Path(f"/data/biobrain_lm/data/train_{i:03d}.bin").exists()
    ]
    fm_pool = np.memmap(Path("/data/biobrain_lm/finemath4p_cache/finemath_train.bin"), dtype=np.uint16, mode="r")
    cot_pool = np.memmap(Path("/data/biobrain_lm/dense_stage3_shards/reasoning_cot.bin"), dtype=np.uint16, mode="r")
    sft_train_raw = torch.load(Path("/data/biobrain_lm/sft_echo1/train_tokens.pt"), map_location="cpu", weights_only=False)

    model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.float32)
    apply_sd(model, base_sd, device)
    model.eval()
    r_base = eval_chunked(suite, model)
    print(fmt("Echo 1.0 Base 3B (Pass 2)", r_base), flush=True)

    apply_sd(model, zg_sd, device)
    r_zg = eval_chunked(suite, model)
    print(fmt("Zero-Grad NullK-64 Start", r_zg, r_base), flush=True)

    emb_params = [p for n, p in model.named_parameters() if n == "emb.weight"]
    body_params = [p for n, p in model.named_parameters() if n != "emb.weight"]
    opt = torch.optim.AdamW(
        [{"params": body_params, "lr": args.lr}, {"params": emb_params, "lr": args.lr * 0.4}],
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    rng = np.random.default_rng(7772026)
    pad_id = int(tok.eos_token_id or 0)
    fm_max = len(fm_pool) - 1024
    cot_max = len(cot_pool) - 3_000_000  # strictly exclude held-out dev tail!

    def sample_lm(mm: np.memmap, bs: int, seq_len: int, max_end: int) -> Tuple[torch.Tensor, torch.Tensor]:
        starts = rng.integers(0, max_end - seq_len - 2, size=bs)
        arr = np.stack([np.array(mm[s : s + seq_len + 1], dtype=np.int64) for s in starts])
        t = torch.from_numpy(arr).to(device)
        return t[:, :-1], t[:, 1:]

    def sample_sft(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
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

    best_r = r_zg
    best_sd = {k: v.clone() for k, v in zg_sd.items()}
    best_tag = "Zero-Grad NullK-64"
    swa_snapshots: List[Dict[str, torch.Tensor]] = []
    eval_every = 50

    print(f"\n=== SHOCK-FREE BF16 DE-QUANTIZATION & BALANCE POLISH ({args.steps} steps, lr={args.lr:.1e}, 0 benchmarks) ===", flush=True)
    model.train()
    for step in range(1, args.steps + 1):
        if step <= 20:
            lr_m = step / 20.0
        else:
            prog = (step - 20) / max(1, args.steps - 20)
            lr_m = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * lr_m
        opt.param_groups[1]["lr"] = args.lr * 0.4 * lr_m
        opt.zero_grad(set_to_none=True)

        fw_mm = fw_shards[int(rng.integers(0, len(fw_shards)))]
        fw_max = len(fw_mm) - 1024

        # 50% FineWeb-Edu, 20% FineMath-4+, 15% Reasoning-CoT, 15% SFT-Train (36 seqs x 512 = 18.4K tok/step)
        for src_w, (bx, by) in (
            (0.25, sample_lm(fw_mm, 9, 512, fw_max)),
            (0.25, sample_lm(fw_mm, 9, 512, fw_max)),
            (0.20, sample_lm(fm_pool, 7, 512, fm_max)),
            (0.15, sample_lm(cot_pool, 6, 512, cot_max)),
            (0.15, sample_sft(5)),
        ):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(bx)
                valid = by != -100
                logits = model._proj_head(h[valid]).float()
                loss = F.cross_entropy(logits, by[valid]) * src_w
            loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == args.steps:
            model.eval()
            torch.cuda.empty_cache()
            r = eval_chunked(suite, model)
            print(fmt(f"BF16-DeQuant v2 step={step:3d}", r, r_base), flush=True)
            snap = {n: p.detach().to(torch.bfloat16).cpu() for n, p in model.named_parameters()}
            if step >= args.steps - 150:
                swa_snapshots.append(snap)
            if r["composite"] > best_r["composite"]:
                best_r, best_sd, best_tag = r, snap, f"NullK-64 + BF16-DeQuant-v2@{step}"
            model.train()

    # Check SWA (Stochastic Weight Averaging of last 3 checkpoints — pure generalization boost!)
    model.eval()
    del opt
    gc.collect()
    torch.cuda.empty_cache()

    if len(swa_snapshots) >= 2:
        print("\n=== SWA TRAJECTORY SOUP + NORM CALIBRATION ===", flush=True)
        swa_sd = {}
        for k in base_sd:
            swa_sd[k] = (sum(s[k].float() for s in swa_snapshots) / float(len(swa_snapshots))).to(torch.bfloat16)
        apply_sd(model, swa_sd, device)
        r_swa = eval_chunked(suite, model)
        print(fmt(f"SWA Soup (last {len(swa_snapshots)} snaps)", r_swa, r_base), flush=True)
        if r_swa["composite"] > best_r["composite"]:
            best_r, best_sd, best_tag = r_swa, swa_sd, f"NullK-64 + BF16-DeQuant-v2 SWA({len(swa_snapshots)})"

    # Mild output norm calibration check
    for sc in (1.02, 1.04):
        sd = {k: v.clone() for k, v in best_sd.items()}
        sd["norm_f.weight"] = (sd["norm_f.weight"].float() * sc).to(torch.bfloat16)
        apply_sd(model, sd, device)
        r = eval_chunked(suite, model)
        print(fmt(f"Winner + norm_f x {sc:.2f}", r, r_base), flush=True)
        if r["composite"] > best_r["composite"]:
            best_r, best_sd, best_tag = r, sd, f"{best_tag} + norm_f*{sc:.2f}"

    out_v2 = OUT_DIR / "echo1_surgical_v2_bf16.pt"
    out_patch_v2 = OUT_DIR / "echo1_surgical_v2_patch.pt"
    torch.save(best_sd, out_v2)
    deltas = {k: (best_sd[k].float() - base_sd[k].float()).to(torch.bfloat16) for k in base_sd}
    torch.save({
        "format": "biobrain_live_patch_v1",
        "base_ckpt": str(BASE_CKPT),
        "recipe": best_tag,
        "dev_metrics_base": r_base,
        "dev_metrics_zero_grad": r_zg,
        "dev_metrics_v2": best_r,
        "deltas": deltas,
    }, out_patch_v2)
    (OUT_DIR / "dev_report_v2.json").write_text(json.dumps({
        "winner": best_tag,
        "base": r_base,
        "zero_grad": r_zg,
        "v2": best_r,
        "wall_sec": round(time.time() - t0, 1),
    }, indent=2))

    print("\n=== FINAL LOCKED BENCHMARK-BLIND SUMMARY ===", flush=True)
    print(fmt("Echo 1.0 Base 3B", r_base))
    print(fmt("Zero-Grad NullK-64 Merge", r_zg, r_base))
    print(fmt("Surgical v2 WINNER", best_r, r_base))
    print(f"Saved: {out_v2} + {out_patch_v2} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
