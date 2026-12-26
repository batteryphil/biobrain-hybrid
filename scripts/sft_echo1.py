#!/usr/bin/env python3
"""Supervised Fine-Tuning (SFT) trainer for BioBrain-Hybrid Echo 1.0 (Loop-150M).

Key architectural choices tailored to Echo 1.0:
  - Native format: ``User:\\n...\\n\\nAssistant:\\n...<|endoftext|>`` (zero cold-start special tokens).
  - Single-conversation length-bucketed right-padded batches (zero Scan/STP cross-doc bleed).
  - Exact masked chunked cross-entropy over assistant + EOS tokens ONLY (``y != -100``).
  - Zero JEPA (``lambda=0``); preserves 2-pass loop (``p1_weight * L_p1 + (1-p1_weight) * L_p2``).
  - Pretraining forgetting guard evaluated on ``val.bin`` and ``finemath_val.bin``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM
from biobrain_hybrid.primal_ops import primal_step_context
from biobrain_hybrid.primal_q8_ops import (
    PrimalQ8LoopOptimizer,
    convert_to_primal_q8,
    export_q8_bf16_state_dict,
)

EOS_ID = 0
VOCAB_SIZE = 49152

TEST_CHAT_PROMPTS: List[Tuple[str, str]] = [
    ("General", "Who were the Romans and why is the Roman Empire famous?"),
    ("Science", "Explain photosynthesis in two clear sentences."),
    ("Math", "Solve 2x + 6 = 14 step by step."),
    ("Python", "Write a short Python function fibonacci(n) that returns the nth Fibonacci number."),
    ("Summarize", "Summarize in one sentence: Water evaporates from oceans, condenses into clouds, and falls back to Earth as rain or snow, repeating continuously."),
    ("Commonsense", "Give two quick tips for studying effectively before an exam."),
]


def encode_conversation(
    turns: Sequence[Tuple[str, str]],
    tokenizer,
    max_len: int = 768,
    eos_id: int = EOS_ID,
    min_sup_tokens: int = 8,
) -> Optional[Tuple[List[int], List[int]]]:
    """Encode a list of ``(user_text, assistant_text)`` turns in Echo 1.0 native format.

    Format:
      Turn 0: ``User:\\n{u0}\\n\\nAssistant:\\n{a0}<|endoftext|>``
      Turn k: ``\\n\\nUser:\\n{uk}\\n\\nAssistant:\\n{ak}<|endoftext|>``

    Only assistant response tokens and their terminating ``eos_id`` are supervised;
    all prompt/prefix tokens receive label ``-100``.
    Returns ``None`` if total length exceeds ``max_len`` (never truncates answers!).
    """
    if not turns:
        return None
    ids: List[int] = []
    labels: List[int] = []
    total_sup = 0

    for ti, (u_raw, a_raw) in enumerate(turns):
        u_txt = (u_raw or "").strip()
        a_txt = (a_raw or "").strip()
        if not u_txt or not a_txt:
            return None
        sep = "\n\n" if ti > 0 else ""
        prefix = f"{sep}User:\n{u_txt}\n\nAssistant:\n"
        p_ids = tokenizer.encode(prefix, add_special_tokens=False)
        a_ids = tokenizer.encode(a_txt, add_special_tokens=False)
        if not a_ids:
            return None
        # Strip any accidental embedded EOS inside assistant text; we append exactly one EOS at end of turn
        a_ids = [t for t in a_ids if t != eos_id]
        if not a_ids:
            return None
        ids.extend(p_ids)
        labels.extend([-100] * len(p_ids))
        ids.extend(a_ids)
        labels.extend(a_ids)
        ids.append(eos_id)
        labels.append(eos_id)
        total_sup += len(a_ids) + 1
        if len(ids) > max_len:
            return None

    if total_sup < min_sup_tokens or not ids or ids[-1] != eos_id or labels[-1] != eos_id:
        return None
    if any((t < 0 or t >= VOCAB_SIZE) for t in ids):
        return None
    return ids, labels


def collate_bucketed_batch(
    batch: Sequence[Tuple[Sequence[int], Sequence[int]]],
    pad_id: int = EOS_ID,
    pad_mult: int = 64,
    max_seq_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Causal 1-token shift + right-padding to a multiple of ``pad_mult``.

    Guarantees:
      - ``x[i] = ids[:-1]``, ``y[i] = labels[1:]``
      - Right-padding tokens use ``x=pad_id``, ``y=-100`` (never bleed backward in causal model)
    """
    assert len(batch) > 0
    raw_lens = [len(item[0]) - 1 for item in batch]
    longest = max(1, max(raw_lens))
    padded_len = ((longest + pad_mult - 1) // pad_mult) * pad_mult
    if max_seq_len is not None:
        padded_len = min(padded_len, max_seq_len)

    bsz = len(batch)
    x = torch.full((bsz, padded_len), pad_id, dtype=torch.long)
    y = torch.full((bsz, padded_len), -100, dtype=torch.long)
    for i, (ids, lbls) in enumerate(batch):
        ids_t = ids if torch.is_tensor(ids) else torch.tensor(ids, dtype=torch.long)
        lbl_t = lbls if torch.is_tensor(lbls) else torch.tensor(lbls, dtype=torch.long)
        seq_l = min(ids_t.numel() - 1, padded_len)
        if seq_l <= 0:
            continue
        x[i, :seq_l] = ids_t[:seq_l].to(torch.long)
        y[i, :seq_l] = lbl_t[1 : seq_l + 1].to(torch.long)
    return x, y


def masked_chunked_ce(model: BioHybridForCausalLM, h_flat: torch.Tensor, y_flat: torch.Tensor) -> torch.Tensor:
    """Exact masked chunked cross-entropy selecting ONLY ``y != -100`` before ``lm_head``.

    Fixes ``BioHybridForCausalLM._chunked_ce`` dividing by ``y_flat.numel()`` and skips
    wasted vocab projections on prompt/pad tokens.
    """
    valid_idx = (y_flat != -100).nonzero(as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        return h_flat.sum() * 0.0

    hv = h_flat.index_select(0, valid_idx)
    yv = y_flat.index_select(0, valid_idx)
    chunk = int(getattr(model.config, "ce_chunk_toks", 1024))
    sc = float(getattr(model.config, "logit_softcap", 0.0))

    loss_sum = torch.zeros((), device=hv.device, dtype=torch.float32)
    for start in range(0, n_valid, chunk):
        end = min(start + chunk, n_valid)
        hc = hv[start:end]
        if model.lm_head is not None:
            logits_c = model.lm_head(hc)
        else:
            logits_c = F.linear(hc, model.emb.weight)
        if sc > 0.0:
            logits_c = torch.tanh(logits_c * (1.0 / sc)) * sc
        loss_sum = loss_sum + F.cross_entropy(logits_c.float(), yv[start:end], reduction="sum")
    return loss_sum / float(n_valid)


class BucketBatchSampler:
    """Deterministic length-bucketed batch sampler (mega-bucket jitter + batch shuffle)."""

    def __init__(self, lengths: Sequence[int], batch_size: int, seed: int = 42, mega_mult: int = 64):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.mega_mult = int(mega_mult)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch * 1009)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        mega_sz = max(self.batch_size, self.batch_size * self.mega_mult)
        batches: List[List[int]] = []
        for s in range(0, len(indices), mega_sz):
            chunk = indices[s : s + mega_sz]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b : b + self.batch_size])
        rng.shuffle(batches)
        for batch in batches:
            yield batch


def _atomic_save(obj: Dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _export_bf16_sd(model: BioHybridForCausalLM, use_q8: bool) -> Dict[str, torch.Tensor]:
    if use_q8:
        return export_q8_bf16_state_dict(model)
    return {
        k: (v.detach().to(device="cpu", dtype=torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }


@torch.no_grad()
def eval_sft_val(
    model: BioHybridForCausalLM,
    val_items: Sequence[Tuple[torch.Tensor, torch.Tensor, str]],
    batch_size: int,
    device: torch.device,
    max_seq_len: int,
    p1_weight: float = 0.10,
) -> Dict[str, float]:
    model.eval()
    sampler = BucketBatchSampler([len(it[0]) for it in val_items], batch_size=batch_size, seed=777)
    tot_p2, tot_p1, n_toks = 0.0, 0.0, 0
    for b_idx in sampler:
        sub = [(val_items[i][0], val_items[i][1]) for i in b_idx]
        x, y = collate_bucketed_batch(sub, pad_id=EOS_ID, pad_mult=64, max_seq_len=max_seq_len)
        n_val = int((y != -100).sum().item())
        if n_val == 0:
            continue
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        y_flat = y.reshape(-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h_final, pass_h = model.forward_hidden(x, return_pass_hiddens=True, checkpoint_mode="none")
            l_p2 = masked_chunked_ce(model, h_final.reshape(-1, model.config.emb_dim), y_flat)
            if len(pass_h) > 1 and p1_weight > 0.0:
                hp = model.norm_f(pass_h[0].reshape(-1, model.config.d_model))
                if model.factorized:
                    hp = model.head_dn(hp)
                l_p1 = masked_chunked_ce(model, hp, y_flat)
            else:
                l_p1 = l_p2
        tot_p2 += float(l_p2.item()) * n_val
        tot_p1 += float(l_p1.item()) * n_val
        n_toks += n_val
    model.train()
    p2 = tot_p2 / max(1, n_toks)
    p1 = tot_p1 / max(1, n_toks)
    return {
        "sft_val_p2_loss": round(p2, 4),
        "sft_val_p2_ppl": round(float(math.exp(min(20.0, p2))), 3),
        "sft_val_p1_loss": round(p1, 4),
        "sft_val_loop_gain": round(p1 - p2, 4),
    }


@torch.no_grad()
def eval_pretrain_guard(
    model: BioHybridForCausalLM,
    val_bin: Optional[str],
    math_val_bin: Optional[str],
    device: torch.device,
    seq_len: int = 1024,
    n_batches: int = 16,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not val_bin or not os.path.exists(val_bin):
        return out
    model.eval()
    for path, prefix, seed in ((val_bin, "pt_val", 12345), (math_val_bin, "pt_math", 54321)):
        if not path or not os.path.exists(path):
            continue
        arr = np.memmap(path, dtype=np.uint16, mode="r")
        rng = np.random.default_rng(seed)
        p2_sum = 0.0
        for _ in range(n_batches):
            st = rng.integers(0, len(arr) - seq_len - 1, size=4)
            rows = np.stack([np.asarray(arr[s : s + seq_len + 1], dtype=np.int64) for s in st], axis=0)
            t = torch.from_numpy(rows).to(device, non_blocking=True)
            x, y = t[:, :-1], t[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_final, _ = model.forward_hidden(x, return_pass_hiddens=True, checkpoint_mode="none")
                l_p2 = masked_chunked_ce(model, h_final.reshape(-1, model.config.emb_dim), y.reshape(-1))
            p2_sum += float(l_p2.item())
        loss = p2_sum / n_batches
        out[f"{prefix}_ppl"] = round(float(math.exp(min(20.0, loss))), 3)
    model.train()
    return out


@torch.no_grad()
def generate_chat_samples(
    model: BioHybridForCausalLM,
    tokenizer,
    device: torch.device,
    max_new: int = 96,
) -> List[Dict[str, str]]:
    model.eval()
    eos_id = int(tokenizer.eos_token_id or EOS_ID)
    samples: List[Dict[str, str]] = []
    for label, prompt in TEST_CHAT_PROMPTS:
        torch.manual_seed(42)
        formatted = f"User:\n{prompt}\n\nAssistant:\n"
        ids = torch.tensor([tokenizer.encode(formatted, add_special_tokens=False)], dtype=torch.long, device=device)
        out = model.generate(
            ids,
            max_new_tokens=max_new,
            temperature=0.4,
            top_p=0.9,
            repetition_penalty=1.08,
            eos_token_id=eos_id,
            use_cache=True,
        )
        reply = tokenizer.decode(out[0, ids.shape[1] :].tolist(), skip_special_tokens=True).strip()
        samples.append({"label": label, "prompt": prompt, "reply": reply})
    model.train()
    return samples


def main() -> None:
    p = argparse.ArgumentParser(description="SFT trainer for BioBrain-Hybrid Echo 1.0")
    p.add_argument("--base-ckpt", type=str, default="/data/biobrain_lm/runs/loop_150m_3b/final_3B_bf16.pt")
    p.add_argument("--config", type=str, default="/data/biobrain_lm/runs/loop_150m_3b/config.json")
    p.add_argument("--sft-dir", type=str, default="/data/biobrain_lm/sft_echo1")
    p.add_argument("--out-dir", type=str, default="/data/biobrain_lm/runs/echo1_sft")
    p.add_argument("--optim", type=str, default="bf16_adamw", choices=["bf16_adamw", "primal_q8"])
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-max", type=float, default=3e-5)
    p.add_argument("--lr-min", type=float, default=3e-6)
    p.add_argument("--q8-vote-gain-max", type=float, default=1.5)
    p.add_argument("--q8-vote-gain-min", type=float, default=0.3)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--p1-weight", type=float, default=0.10)
    p.add_argument("--max-len", type=int, default=768)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--val-bin", type=str, default="/data/biobrain_lm/data/val.bin")
    p.add_argument("--math-val-bin", type=str, default="/data/biobrain_lm/finemath4p_cache/finemath_val.bin")
    p.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--mem-fraction", type=float, default=0.92)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "ROCm GPU required for SFT training"
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_dir = Path(args.sft_dir)
    train_items = torch.load(sft_dir / "train_tokens.pt", map_location="cpu", weights_only=False)
    val_items = torch.load(sft_dir / "val_tokens.pt", map_location="cpu", weights_only=False)
    print(f"[Data] Loaded train={len(train_items):,} val={len(val_items):,} from {sft_dir}", flush=True)

    cfg = BioHybridConfig.from_json(args.config)
    cfg.max_seq_len = max(cfg.max_seq_len, args.max_len)
    model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.float32)
    sd = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    del sd
    print(f"[Model] Loaded base checkpoint {args.base_ckpt} ({model.count_params()['total']/1e6:.2f}M params)", flush=True)

    use_q8 = args.optim == "primal_q8"
    sampler = BucketBatchSampler([len(it[0]) for it in train_items], batch_size=args.batch_size, seed=args.seed)
    steps_per_epoch = max(1, (len(sampler) + args.grad_accum - 1) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_steps * args.warmup_frac)))

    primal_layers = []
    opt_p: Optional[PrimalQ8LoopOptimizer] = None
    adam_opt: Optional[torch.optim.AdamW] = None
    if use_q8:
        primal_layers = convert_to_primal_q8(model, headroom=1.05, cache_loop_dequant=True, scale_aware_votes=True)
        opt_p = PrimalQ8LoopOptimizer(
            model,
            primal_layers,
            lr_max=args.lr_max,
            lr_min=args.lr_min,
            vote_gain_start=args.q8_vote_gain_max,
            vote_gain_end=args.q8_vote_gain_min,
            threshold_start=16,
            threshold_end=20,
            decay_start=0.92,
            decay_end=0.97,
            discrete_wd=0.01,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            cooldown_frac=0.90,
            grad_accum=args.grad_accum,
        )
    else:
        decay_p, nodecay_p = [], []
        for n, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "norm" in n or "bias" in n or "logit" in n or "alpha" in n or "gate" in n:
                nodecay_p.append(param)
            else:
                decay_p.append(param)
        adam_opt = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": args.weight_decay},
                {"params": nodecay_p, "weight_decay": 0.0},
            ],
            lr=args.lr_max,
            betas=(0.9, 0.95),
            fused=True,
        )

    def _lr_at(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return args.lr_max * float(step_idx + 1) / float(warmup_steps)
        prog = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return args.lr_min + 0.5 * (args.lr_max - args.lr_min) * (1.0 + math.cos(math.pi * prog))

    # Step-0 baseline eval (SFT val + pretrain forgetting guard)
    ev0 = eval_sft_val(model, val_items, args.batch_size, device, args.max_len, args.p1_weight)
    pg0 = eval_pretrain_guard(model, args.val_bin, args.math_val_bin, device)
    print(f"[EVAL @ 0] {ev0} | {pg0}", flush=True)
    best_val_loss = ev0["sft_val_p2_loss"]
    metrics_path = out_dir / "sft_metrics.jsonl"
    with open(metrics_path, "a") as mf:
        mf.write(json.dumps({"step": 0, "epoch": 0, **ev0, **pg0}) + "\n")

    global_step = 0
    t0 = time.perf_counter()
    tok_seen = 0
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        all_batches = list(sampler)
        for b0 in range(0, len(all_batches), args.grad_accum):
            group = all_batches[b0 : b0 + args.grad_accum]
            n_ga = len(group)
            if use_q8 and opt_p is not None:
                opt_p.zero_grad()
            elif adam_opt is not None:
                lr_now = _lr_at(global_step)
                for pg in adam_opt.param_groups:
                    pg["lr"] = lr_now
                adam_opt.zero_grad(set_to_none=True)

            loss_acc = 0.0
            p2_acc = 0.0
            ctx = primal_step_context(primal_layers, cache_dequant=True) if use_q8 else torch.enable_grad()
            with ctx:
                for b_idx in group:
                    sub = [(train_items[i][0], train_items[i][1]) for i in b_idx]
                    x, y = collate_bucketed_batch(sub, pad_id=EOS_ID, pad_mult=64, max_seq_len=args.max_len)
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    y_flat = y.reshape(-1)
                    tok_seen += int((y_flat != -100).sum().item())
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_final, pass_h = model.forward_hidden(x, return_pass_hiddens=True, checkpoint_mode="none")
                        l_p2 = masked_chunked_ce(model, h_final.reshape(-1, cfg.emb_dim), y_flat)
                        loss = (1.0 - args.p1_weight) * l_p2
                        if len(pass_h) > 1 and args.p1_weight > 0.0:
                            hp = model.norm_f(pass_h[0].reshape(-1, cfg.d_model))
                            if model.factorized:
                                hp = model.head_dn(hp)
                            l_p1 = masked_chunked_ce(model, hp, y_flat)
                            loss = loss + args.p1_weight * l_p1
                        (loss / float(n_ga)).backward()
                    loss_acc += float(loss.detach().item()) / float(n_ga)
                    p2_acc += float(l_p2.detach().item()) / float(n_ga)

            global_step += 1
            if use_q8 and opt_p is not None:
                st = opt_p.step(return_flip_pct=(global_step % args.log_every == 0))
                lr_log = st["lr"]
                if global_step % 250 == 0:
                    opt_p.rebalance_scales(rail_trigger=122, grow_factor=1.12, max_d=0.50)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                adam_opt.step()
                lr_log = _lr_at(global_step - 1)

            if global_step == 1 or global_step % args.log_every == 0 or global_step == total_steps:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"step {global_step:4d}/{total_steps} (ep {epoch}) | sft_loss={loss_acc:.4f} p2={p2_acc:.4f} | "
                    f"lr={lr_log:.2e} | sup_tok={tok_seen/1e6:.2f}M | {dt/60:.1f}m",
                    flush=True,
                )

            if global_step % args.eval_every == 0 or global_step == total_steps:
                ev = eval_sft_val(model, val_items, args.batch_size, device, args.max_len, args.p1_weight)
                pg = eval_pretrain_guard(model, args.val_bin, args.math_val_bin, device)
                print(f"  [EVAL @{global_step:4d}] {ev} | {pg}", flush=True)
                with open(metrics_path, "a") as mf:
                    mf.write(json.dumps({"step": global_step, "epoch": epoch, **ev, **pg}) + "\n")
                if ev["sft_val_p2_loss"] < best_val_loss:
                    best_val_loss = ev["sft_val_p2_loss"]
                    _atomic_save(_export_bf16_sd(model, use_q8), out_dir / "best_sft_bf16.pt")
                    print(f"  [BEST] Updated best_sft_bf16.pt (sft_val_p2_loss={best_val_loss:.4f})", flush=True)

    _atomic_save(_export_bf16_sd(model, use_q8), out_dir / "final_sft_bf16.pt")
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    samples = generate_chat_samples(model, tok, device)
    (out_dir / "chat_samples.json").write_text(json.dumps(samples, indent=2))
    print(f"\n[DONE] Saved final_sft_bf16.pt & chat_samples.json (best_sft_val_loss={best_val_loss:.4f})", flush=True)
    for s in samples:
        print(f"  [{s['label']}] {s['reply'][:160].replace(chr(10), ' ')}", flush=True)


if __name__ == "__main__":
    main()
