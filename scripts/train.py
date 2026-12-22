#!/usr/bin/env python3
"""Portable BF16 + Custom Triton Training Script for BioBrain-Hybrid."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM


def get_lr(step: int, total: int, warmup: int, lr_max: float, lr_min: float) -> float:
    if step < warmup:
        return lr_max * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    p = argparse.ArgumentParser(description="Train BioBrain-Hybrid on uint16 token .bin shards")
    p.add_argument("--preset", type=str, default="50m", choices=["50m", "150m", "350m"])
    p.add_argument("--data-dir", type=str, required=True, help="Directory with train_*.bin uint16 shards")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--micro-bs", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--lr-max", type=float, default=1.5e-3)
    p.add_argument("--lr-min", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--mem-fraction", type=float, default=0.85, help="Per-process VRAM safety cap")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    assert torch.cuda.is_available(), "GPU with Triton support required for scripts/train.py"
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    shards = [np.memmap(str(sp), dtype=np.uint16, mode="r") for sp in sorted(Path(args.data_dir).glob("*.bin"))]
    assert shards, f"No uint16 .bin shards found in {args.data_dir}"
    weights = np.array([len(s) for s in shards], dtype=np.float64)
    weights /= weights.sum()

    cfg = BioHybridConfig.from_preset(args.preset)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    model = BioHybridForCausalLM(cfg).to(device)
    print(f"[BioHybrid-{args.preset}] params={model.count_params()} | kv_cache={model.kv_cache_bytes_per_tok_bf16()/1024:.2f} KB/tok")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_max, betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json(out_dir / "config.json")

    start_step = 0
    latest = out_dir / "latest.pt"
    if args.resume and latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        print(f"[Resume] step={start_step}/{args.steps}")

    t0 = time.perf_counter()
    toks_per_step = args.micro_bs * args.grad_accum * args.seq_len
    for step in range(start_step, args.steps):
        model.train()
        lr = get_lr(step, args.steps, args.warmup, args.lr_max, args.lr_min)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(args.grad_accum):
            sids = rng.choice(len(shards), size=args.micro_bs, p=weights)
            rows = []
            for sid in sids:
                arr = shards[sid]
                st = int(rng.integers(0, len(arr) - args.seq_len - 1))
                rows.append(np.asarray(arr[st : st + args.seq_len + 1], dtype=np.int64))
            batch = torch.from_numpy(np.stack(rows, axis=0)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.chunked_loss(batch[:, :-1], batch[:, 1:])
                (loss / args.grad_accum).backward()
            loss_val += float(loss.item()) / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        cur = step + 1
        if cur % 100 == 0 or cur == start_step + 1:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tps = ((cur - start_step) * toks_per_step) / max(dt, 1e-6)
            print(f"step {cur:5d}/{args.steps} | loss={loss_val:.4f} | lr={lr:.2e} | {tps:,.0f} tok/s", flush=True)
        if cur % args.save_every == 0:
            torch.save({"step": cur, "model": model.state_dict(), "opt": opt.state_dict()}, latest)

    torch.save(model.state_dict(), out_dir / "model.pt")
    print(f"[Done] Saved {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
