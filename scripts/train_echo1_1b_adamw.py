#!/usr/bin/env python3
"""
Echo-1 1B (`loop_1b`) Pure Fused-AdamW Pretraining Script with Infinite Resumable HF Streaming.

Identical architecture, multi-pass (0.15 / 0.85) CE loss, VICReg JEPA auxiliary, logit softcap,
FastKAN recurrence bridge, Block Attention Residuals, SmolLM2 tokenizer, and 3-stage curriculum
as Echo-1 150M — swapping PRIMAL out for pure fused BF16/FP32 AdamW + WSD schedule + >1.7T-token
infinite HuggingFace streaming + Google Drive / HuggingFace Hub auto-checkpointing for Google Colab
H100 / A100 (1,000 CUs/month).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM, Echo2Config, Echo2ForCausalLM
from biobrain_hybrid.infinite_stream import (
    DEFAULT_INFINITE_POOLS,
    HFStreamSpec,
    InfiniteEchoDataLoader,
    build_or_load_val_buffers,
)
from biobrain_hybrid.jepa import HybridJEPAPredictor, JEPAConfig


def stage_and_weights(progress: float, stage_mode: str = "auto") -> Tuple[str, Dict[str, float]]:
    if stage_mode == "s1" or (stage_mode == "auto" and progress < 0.60):
        return "S1_foundation", {
            "fineweb": 0.60,
            "cosmopedia": 0.20,
            "finemath": 0.12,
            "code": 0.08,
            "reasoning": 0.00,
        }
    if stage_mode == "s2" or (stage_mode == "auto" and progress < 0.85):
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


def jepa_lambda_at(
    step: int,
    total_steps: int,
    lam_max: float,
    start_step: int,
    warmup: int,
    anneal_frac: float,
    schedule: str = "wsd",
    cooldown_start: int = -1,
    cooldown_steps: int = 0,
) -> float:
    if lam_max <= 0.0 or step < start_step:
        return 0.0
    rel = step - start_step
    if warmup > 0 and rel < warmup:
        return lam_max * float(rel + 1) / float(warmup)
    if schedule == "wsd":
        if cooldown_start >= 0 and cooldown_steps > 0 and step >= cooldown_start:
            prog = float(step - cooldown_start) / float(max(1, cooldown_steps))
            return lam_max * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return lam_max
    if anneal_frac > 0.0:
        start_anneal = int(total_steps * (1.0 - anneal_frac))
        if step >= start_anneal:
            prog = float(step - start_anneal) / float(max(1, total_steps - start_anneal))
            return lam_max * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return lam_max


def compute_lr(
    step: int,
    total_steps: int,
    warmup: int,
    lr_max: float,
    lr_min: float,
    schedule: str = "wsd",
    cooldown_start: int = -1,
    cooldown_steps: int = 0,
) -> float:
    if step < warmup:
        return lr_max * float(step + 1) / float(max(1, warmup))
    if schedule == "wsd":
        if cooldown_start >= 0 and cooldown_steps > 0 and step >= cooldown_start:
            prog = float(step - cooldown_start) / float(max(1, cooldown_steps))
            prog = min(1.0, max(0.0, prog))
            return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        return lr_max
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    prog = min(1.0, max(0.0, prog))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def build_adamw_param_groups(model: nn.Module, weight_decay: float) -> List[Dict[str, Any]]:
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lname = name.lower()
        is_no_decay = (
            p.ndim < 2
            or "emb" in lname
            or "lm_head" in lname
            or "norm" in lname
            or "bias" in lname
            or "attn_res" in lname
            or "kan_bridge" in lname
        )
        if is_no_decay:
            no_decay.append(p)
        else:
            decay.append(p)
    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _atomic_save(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _export_bf16_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    raw = getattr(model, "_orig_mod", model)
    return {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in raw.state_dict().items()}


def _upload_milestone_async(hf_repo: str, local_dir: Path, tag: str, private: bool = True) -> None:
    def _worker() -> None:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id=hf_repo, repo_type="model", private=private, exist_ok=True)
            for fname in ("config.json", "metrics.jsonl", f"milestone_{tag}_bf16.pt"):
                fp = local_dir / fname
                if fp.exists():
                    path_in_repo = fname if fname != f"milestone_{tag}_bf16.pt" else f"milestones/{fname}"
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=path_in_repo,
                        repo_id=hf_repo,
                        repo_type="model",
                        commit_message=f"Echo-1 1B AdamW milestone {tag}",
                    )
            print(f"[HF-Upload] Uploaded milestone {tag} -> https://huggingface.co/{hf_repo}", flush=True)
        except Exception as exc:
            print(f"[HF-Upload WARN] milestone {tag} upload failed (local Drive copy safe): {exc}", flush=True)

    t = threading.Thread(target=_worker, daemon=True, name=f"hf-upload-{tag}")
    t.start()


@torch.no_grad()
def run_validation(
    model: BioHybridForCausalLM,
    val_buffers: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    use_amp = device.type == "cuda"
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if use_amp else contextlib.nullcontext
    res: Dict[str, float] = {}
    for name, buf in val_buffers.items():
        n = buf.shape[0]
        p1_sum, p2_sum, cnt = 0.0, 0.0, 0
        for i in range(0, n, batch_size):
            sl = buf[i : i + batch_size].to(device=device, dtype=torch.long)
            x, y = sl[:, :-1], sl[:, 1:]
            with amp_ctx():
                h_final, pass_h = model.forward_hidden(x, return_pass_hiddens=True, checkpoint_mode="none")
                l_p2 = model._chunked_ce(h_final.reshape(-1, h_final.shape[-1]), y.reshape(-1))
                p2_sum += float(l_p2.item()) * x.shape[0]
                if len(pass_h) > 1:
                    hp = model.norm_f(pass_h[0].reshape(-1, pass_h[0].shape[-1]))
                    if model.factorized:
                        hp = model.head_dn(hp)
                    l_p1 = model._chunked_ce(hp, y.reshape(-1))
                    p1_sum += float(l_p1.item()) * x.shape[0]
                cnt += x.shape[0]
        p2_loss = p2_sum / max(1, cnt)
        res[f"val_{name}_p2_loss"] = round(p2_loss, 4)
        res[f"val_{name}_p2_ppl"] = round(math.exp(min(20.0, p2_loss)), 3)
        if p1_sum > 0.0:
            p1_loss = p1_sum / max(1, cnt)
            res[f"val_{name}_p1_ppl"] = round(math.exp(min(20.0, p1_loss)), 3)
    model.train()
    return res


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Echo-1/Echo-2 1B with pure fused AdamW + infinite HF streaming")
    p.add_argument("--arch", type=str, default="echo1", choices=["echo1", "echo2"], help="Architecture: echo1 (loop_1b) or echo2 (etz_1b)")
    p.add_argument("--preset", type=str, default="loop_1b")
    p.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--out-dir", type=str, required=True, help="Output & checkpoint directory (e.g. /content/drive/MyDrive/echo1_1b)")
    p.add_argument("--steps", type=int, default=30000, help="Target step ceiling for this session/run (e.g. 30000 * 262144 = 7.86B tok)")
    p.add_argument("--batch-size", type=int, default=16, help="Micro-batch size per forward pass")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--grad-accum", type=int, default=8, help="16 * 8 * 2048 = 262,144 tokens/step")
    p.add_argument("--lr-max", type=float, default=3.0e-4)
    p.add_argument("--lr-min", type=float, default=1.5e-5)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--cooldown-start-step", type=int, default=-1, help="WSD step to begin cosine decay (-1 = stay on stable plateau)")
    p.add_argument("--cooldown-steps", type=int, default=0, help="Length of WSD cosine cooldown phase")
    p.add_argument("--stage-mode", type=str, default="auto", choices=["auto", "s1", "s2", "s3"])
    p.add_argument("--curriculum-tokens", type=float, default=20e9, help="Token horizon over which auto S1->S2->S3 progresses")
    p.add_argument("--checkpoint-mode", type=str, default="pass0", choices=["none", "pass0", "pass01", "pass", "every2", "block"])
    p.add_argument("--aux-subsample", type=float, default=0.125)
    p.add_argument("--jepa-lambda", type=float, default=0.025)
    p.add_argument("--jepa-mode", type=str, default="vicreg", choices=["vicreg", "infonce", "ema_infonce", "dual_loop"])
    p.add_argument("--jepa-start-step", type=int, default=1500)
    p.add_argument("--jepa-warmup", type=int, default=1000)
    p.add_argument("--jepa-anneal-frac", type=float, default=0.15)
    p.add_argument("--val-seqs", type=int, default=64)
    p.add_argument("--shuffle-buffer", type=int, default=2048)
    p.add_argument("--prefetch-batches", type=int, default=16)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--milestone-toks", type=str, default="1000000000,2000000000,3000000000,5000000000,7500000000,10000000000,15000000000,20000000000")
    p.add_argument("--hf-repo", type=str, default="", help="Optional private HF repo to auto-backup milestones (e.g. batteryphil/Echo-1-1B-AdamW)")
    p.add_argument("--hf-public", action="store_true", help="Make HF repo public (default: private)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile(model) for H100/A100 throughput boost")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    return p


def run_training(
    args: argparse.Namespace,
    cfg_override: Optional[BioHybridConfig] = None,
    encode_fn_override: Optional[Callable[[str], List[int]]] = None,
    eos_token_id_override: Optional[int] = None,
    pools_override: Optional[Dict[str, List[HFStreamSpec]]] = None,
    stream_factory_override: Optional[Callable[[HFStreamSpec, int, int], Iterable[Dict[str, Any]]]] = None,
    device_override: Optional[torch.device] = None,
) -> Dict[str, Any]:
    device = device_override or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if encode_fn_override is not None:
        encode_fn = encode_fn_override
        eos_id = int(eos_token_id_override if eos_token_id_override is not None else 0)
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
        encode_fn = lambda s: tok.encode(s, add_special_tokens=False)

    if cfg_override is not None:
        cfg = cfg_override
    elif args.arch == "echo2":
        cfg = Echo2Config.from_preset(args.preset)
    else:
        cfg = BioHybridConfig.from_preset(args.preset)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    cfg.to_json(out_dir / "config.json")

    if args.arch == "echo2":
        model = Echo2ForCausalLM(cfg).to(device=device, dtype=torch.float32)
    else:
        model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.float32)
    raw_model = model
    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    p_counts = raw_model.count_params()
    kv_kb = raw_model.kv_cache_bytes_per_tok_bf16() / 1024.0
    param_groups = build_adamw_param_groups(raw_model, weight_decay=args.weight_decay)
    opt = torch.optim.AdamW(
        param_groups,
        lr=args.lr_max,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    jepa: Optional[HybridJEPAPredictor] = None
    jepa_opt: Optional[torch.optim.Optimizer] = None
    if args.jepa_lambda > 0.0:
        jcfg = JEPAConfig(
            mode=args.jepa_mode,
            horizons=(4, 8),
            proj_dim=min(256, cfg.d_model),
            n_anchors=min(512, args.seq_len),
            temperature=0.07,
            ema_decay=0.995,
            tap="post_coda",
        )
        jepa = HybridJEPAPredictor(cfg.d_model, jcfg).to(device=device, dtype=torch.float32)
        jepa_opt = torch.optim.AdamW(
            jepa.parameters(),
            lr=args.lr_max,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=(device.type == "cuda"),
        )

    val_buffers = build_or_load_val_buffers(
        cache_path=out_dir / "val_buffers.pt",
        encode_fn=encode_fn,
        eos_token_id=eos_id,
        val_seqs=args.val_seqs,
        seq_len=args.seq_len,
        stream_factory=stream_factory_override,
    )

    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    pass_weights = (0.15, 0.85) if cfg.loop_passes == 2 else (0.05, 0.15, 0.80)
    stride = max(1, int(round(1.0 / max(args.aux_subsample, 1e-4)))) if args.aux_subsample < 1.0 else 1
    milestones = sorted({int(x.strip()) for x in args.milestone_toks.split(",") if x.strip()})
    saved_milestones = set()

    loader = InfiniteEchoDataLoader(
        encode_fn=encode_fn,
        eos_token_id=eos_id,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        seed=args.seed,
        pools=pools_override or DEFAULT_INFINITE_POOLS,
        initial_weights=stage_and_weights(0.0, args.stage_mode)[1],
        shuffle_buffer=args.shuffle_buffer,
        skip_val_docs={"fineweb": max(256, args.val_seqs * 4), "finemath": max(256, args.val_seqs * 4)},
        prefetch_batches=args.prefetch_batches,
        stream_factory=stream_factory_override,
    )

    start_step = 0
    best_ppl = float("inf")
    latest_path = out_dir / "latest.pt"
    if args.resume and latest_path.exists():
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_ppl = float(ck.get("best_ppl", float("inf")))
        saved_milestones = set(ck.get("saved_milestones", []))
        if jepa is not None and jepa_opt is not None and ck.get("jepa") is not None:
            jepa.load_state_dict(ck["jepa"])
            jepa_opt.load_state_dict(ck["jepa_opt"])
        if ck.get("stream_state") is not None:
            loader.load_state_dict(ck["stream_state"])
        del ck
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        print(
            f"[Resume] step={start_step:,}/{args.steps:,} ({start_step * toks_per_step / 1e9:.3f}B tok) | "
            f"best_ppl={best_ppl:.3f} | milestones={sorted(saved_milestones)}",
            flush=True,
        )

    run_meta = {
        "args": vars(args),
        "params": p_counts,
        "kv_cache_kb_per_tok": kv_kb,
        "toks_per_step": toks_per_step,
        "device": str(device),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    banner_tag = "Echo-2 AdamW" if args.arch == "echo2" else "Echo-1 AdamW"
    print(
        f"[{banner_tag}] preset={args.preset} | params={p_counts['total']/1e6:.2f}M (body={p_counts['body']/1e6:.2f}M) | "
        f"kv={kv_kb:.1f} KB/tok | tok/step={toks_per_step:,} | ckpt_mode={args.checkpoint_mode} | device={device}",
        flush=True,
    )

    stop_requested = {"flag": False}

    def _handle_sig(_sig, _frame) -> None:
        stop_requested["flag"] = True
        print("\n[Signal] Graceful shutdown requested — finishing current step and saving checkpoint...", flush=True)

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
    prev_sigint = signal.signal(signal.SIGINT, _handle_sig)

    def _save_full_checkpoint(step_done: int) -> None:
        payload = {
            "step": step_done,
            "tokens_seen": step_done * toks_per_step,
            "best_ppl": best_ppl,
            "saved_milestones": sorted(saved_milestones),
            "model": raw_model.state_dict(),
            "opt": opt.state_dict(),
            "jepa": jepa.state_dict() if jepa is not None else None,
            "jepa_opt": jepa_opt.state_dict() if jepa_opt is not None else None,
            "stream_state": loader.state_dict(),
        }
        _atomic_save(payload, latest_path)

    use_amp = device.type == "cuda"
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if use_amp else contextlib.nullcontext
    metrics_path = out_dir / "metrics.jsonl"
    last_stage = None
    final_metrics: Dict[str, Any] = {}
    t_log = time.perf_counter()
    toks_since_log = 0

    loader.start()
    try:
        for step in range(start_step, args.steps):
            model.train()
            tokens_before = step * toks_per_step
            prog = float(tokens_before) / float(max(1.0, args.curriculum_tokens))
            stage_name, stage_w = stage_and_weights(prog, args.stage_mode)
            if stage_name != last_stage:
                last_stage = stage_name
                loader.set_weights(stage_w)
                print(
                    f"[Stage] step={step:,} ({tokens_before/1e9:.3f}B tok) -> {stage_name} weights={stage_w}",
                    flush=True,
                )

            lr_now = compute_lr(
                step=step,
                total_steps=args.steps,
                warmup=args.warmup,
                lr_max=args.lr_max,
                lr_min=args.lr_min,
                schedule=args.schedule,
                cooldown_start=args.cooldown_start_step,
                cooldown_steps=args.cooldown_steps,
            )
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)

            lam = jepa_lambda_at(
                step=step,
                total_steps=args.steps,
                lam_max=args.jepa_lambda,
                start_step=args.jepa_start_step,
                warmup=args.jepa_warmup,
                anneal_frac=args.jepa_anneal_frac,
                schedule=args.schedule,
                cooldown_start=args.cooldown_start_step,
                cooldown_steps=args.cooldown_steps,
            )
            if jepa_opt is not None:
                for pg in jepa_opt.param_groups:
                    pg["lr"] = lr_now
                jepa_opt.zero_grad(set_to_none=True)

            ntp_val, p1_val, p2_val, jepa_val = 0.0, 0.0, 0.0, 0.0
            for _ in range(args.grad_accum):
                x, y = loader.next_batch(device=device)
                with amp_ctx():
                    h_final, pass_h = model.forward_hidden(
                        x, return_pass_hiddens=True, checkpoint_mode=args.checkpoint_mode
                    )
                    y_flat = y.reshape(-1)
                    l_p2 = raw_model._chunked_ce(h_final.reshape(-1, cfg.emb_dim), y_flat)
                    loss_ntp = pass_weights[-1] * l_p2
                    if len(pass_h) > 1 and pass_weights[0] > 0.0:
                        hp = pass_h[0].reshape(-1, cfg.d_model)
                        yp = y_flat[::stride] if stride > 1 else y_flat
                        if stride > 1:
                            hp = hp[::stride]
                        hp = raw_model.norm_f(hp)
                        if raw_model.factorized:
                            hp = raw_model.head_dn(hp)
                        l_p1 = raw_model._chunked_ce(hp, yp)
                        loss_ntp = loss_ntp + pass_weights[0] * l_p1
                        p1_val += float(l_p1.detach().item()) / args.grad_accum
                    p2_val += float(l_p2.detach().item()) / args.grad_accum
                    loss_tot = loss_ntp
                    if jepa is not None and lam > 0.0:
                        l_j, ji = jepa(h_final, h_pass1=pass_h[0], h_pre_coda=pass_h[-1])
                        loss_tot = loss_tot + lam * l_j
                        jepa_val += float(ji.get("jepa_total_loss", 0.0)) / args.grad_accum
                    (loss_tot / float(args.grad_accum)).backward()
                ntp_val += float(loss_ntp.detach().item()) / args.grad_accum

            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
            opt.step()
            if jepa is not None and jepa_opt is not None and lam > 0.0:
                torch.nn.utils.clip_grad_norm_(jepa.parameters(), args.grad_clip)
                jepa_opt.step()
                if jepa.use_ema:
                    jepa.update_ema()

            cur = step + 1
            tokens_seen = cur * toks_per_step
            toks_since_log += toks_per_step

            want_log = (cur == start_step + 1) or (cur % args.log_every == 0) or (cur == args.steps)
            want_eval = (cur % args.eval_every == 0) or (cur == args.steps)
            want_save = (cur % args.save_every == 0) or (cur == args.steps) or stop_requested["flag"]

            if want_log:
                dt = max(1e-6, time.perf_counter() - t_log)
                tps = toks_since_log / dt
                vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                row: Dict[str, Any] = {
                    "step": cur,
                    "tokens_seen": tokens_seen,
                    "stage": stage_name,
                    "lr": round(lr_now, 7),
                    "ntp": round(ntp_val, 4),
                    "p1": round(p1_val, 4),
                    "p2": round(p2_val, 4),
                    "jepa": round(jepa_val, 4),
                    "jepa_lam": round(lam, 5),
                    "gnorm": round(gnorm, 3),
                    "tok_s": round(tps, 1),
                    "peak_vram_gb": round(vram_gb, 2),
                }
                print(
                    f"[step {cur:6d}/{args.steps} | {tokens_seen/1e9:6.3f}B tok] "
                    f"p2={p2_val:.4f} p1={p1_val:.4f} jepa={jepa_val:.4f} | "
                    f"lr={lr_now:.2e} gn={gnorm:.2f} | {tps:,.0f} tok/s | peakVRAM={vram_gb:.1f}GB",
                    flush=True,
                )
                t_log = time.perf_counter()
                toks_since_log = 0
                final_metrics = row
            else:
                row = {"step": cur, "tokens_seen": tokens_seen}

            if want_eval:
                ev = run_validation(raw_model, val_buffers, batch_size=max(1, args.batch_size // 2), device=device)
                row.update(ev)
                fw_ppl = ev.get("val_fineweb_p2_ppl", float("inf"))
                star = ""
                if fw_ppl < best_ppl:
                    best_ppl = fw_ppl
                    _atomic_save(_export_bf16_state_dict(raw_model), out_dir / "best_bf16.pt")
                    star = " *BEST*"
                print(
                    f"  [EVAL step {cur:,}] fineweb_p2_ppl={ev.get('val_fineweb_p2_ppl')} "
                    f"(p1={ev.get('val_fineweb_p1_ppl')}) | finemath_p2_ppl={ev.get('val_finemath_p2_ppl')}{star} | "
                    f"domains={loader.domain_stats()}",
                    flush=True,
                )
                final_metrics = row

            if want_log or want_eval:
                with metrics_path.open("a") as mf:
                    mf.write(json.dumps(row) + "\n")

            if want_save:
                _save_full_checkpoint(cur)

            # Milestone BF16 snapshot + optional async HF Hub backup
            for m_tok in milestones:
                if m_tok not in saved_milestones and tokens_seen >= m_tok:
                    tag = f"{m_tok / 1e9:.2f}B".rstrip("0").rstrip(".") + "B" if m_tok >= 1_000_000_000 else f"{m_tok}tok"
                    if tag.endswith("BB"):
                        tag = tag[:-1]
                    m_path = out_dir / f"milestone_{tag}_bf16.pt"
                    _atomic_save(_export_bf16_state_dict(raw_model), m_path)
                    saved_milestones.add(m_tok)
                    _save_full_checkpoint(cur)
                    print(f"  [MILESTONE] Saved {m_path} at {tokens_seen:,} tokens!", flush=True)
                    if args.hf_repo:
                        _upload_milestone_async(args.hf_repo, out_dir, tag, private=(not args.hf_public))

            if stop_requested["flag"]:
                print(f"[Stopped cleanly at step {cur:,} ({tokens_seen:,} tokens)]", flush=True)
                break
    finally:
        loader.close()
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    return {"final_step": final_metrics.get("step", start_step), "best_ppl": best_ppl, "metrics": final_metrics}


def main() -> None:
    args = build_arg_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
