#!/usr/bin/env python3
"""
Stage 2 & 3: Local 150M Head-to-Head Bake-Off (Echo-1 loop_150m vs Echo-2 etz_150m)
+ 22-Path Weight Report + Causal Lesion Autopsy on /data/biobrain_lm/stage2_corpus/.

Zero cloud cost, bit-identical batches for both models, strict train/val separation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_benchmarks as eb
from biobrain_hybrid import (
    BioHybridConfig,
    BioHybridForCausalLM,
    Echo2Config,
    Echo2ForCausalLM,
    HybridJEPAPredictor,
    JEPAConfig,
)


class ShardPool:
    """Memory-mapped uint16 token shards with reserved tail validation slice."""

    def __init__(self, paths: List[Path], reserve_tail_tokens: int = 0):
        self.arrs: List[np.ndarray] = []
        self.lens: List[int] = []
        for idx, p in enumerate(paths):
            arr = np.memmap(p, dtype=np.uint16, mode="r")
            end = len(arr)
            if idx == len(paths) - 1 and reserve_tail_tokens > 0:
                end = max(0, end - reserve_tail_tokens)
            self.arrs.append(arr[:end])
            self.lens.append(end)
        self.probs = np.array(self.lens, dtype=np.float64)
        self.probs /= self.probs.sum()

    def sample_batch(self, rng: np.random.Generator, B: int, T: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((B, T), dtype=np.int64)
        ys = np.empty((B, T), dtype=np.int64)
        for b in range(B):
            si = int(rng.choice(len(self.arrs), p=self.probs))
            arr = self.arrs[si]
            start = int(rng.integers(0, len(arr) - T - 1))
            seg = arr[start : start + T + 1]
            xs[b] = seg[:-1]
            ys[b] = seg[1:]
        return torch.from_numpy(xs), torch.from_numpy(ys)


def build_val_seqs(shard_path: Path, tail_tokens: int, n_seqs: int, T: int) -> Tuple[torch.Tensor, torch.Tensor]:
    arr = np.memmap(shard_path, dtype=np.uint16, mode="r")
    tail = np.array(arr[-tail_tokens:], dtype=np.int64)
    stride = max(T + 1, (len(tail) - T - 1) // max(1, n_seqs))
    xs, ys = [], []
    for i in range(n_seqs):
        s = i * stride
        if s + T + 1 > len(tail):
            break
        seg = tail[s : s + T + 1]
        xs.append(seg[:-1])
        ys.append(seg[1:])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


@torch.no_grad()
def eval_val_ppl(model, x_val: torch.Tensor, y_val: torch.Tensor, device: torch.device, bs: int = 8, **fwd_kwargs) -> float:
    was_train = model.training
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for i in range(0, x_val.size(0), bs):
        xb = x_val[i : i + bs].to(device)
        yb = y_val[i : i + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(xb, **fwd_kwargs)
            loss_sum = 0.0
            n = h.size(0) * h.size(1)
            hf = h.reshape(-1, h.size(-1))
            yf = yb.reshape(-1)
            for j in range(0, n, 2048):
                logits = model._proj_head(hf[j : j + 2048]).float()
                loss_sum += float(F.cross_entropy(logits, yf[j : j + 2048], reduction="sum").item())
        tot_loss += loss_sum
        tot_tok += n
    if was_train:
        model.train()
    return round(math.exp(min(20.0, tot_loss / max(1, tot_tok))), 3)


def wsd_lr(step: int, total_steps: int, warmup: int, lr_max: float, lr_min: float, cooldown_frac: float = 0.15) -> float:
    if step <= warmup:
        return lr_max * (step / max(1, warmup))
    cd_start = int(total_steps * (1.0 - cooldown_frac))
    if step >= cd_start:
        t = (step - cd_start) / max(1, total_steps - cd_start)
        return lr_max + t * (lr_min - lr_max)
    return lr_max


def jepa_weight(step: int, target_lam: float, start: int, warmup: int) -> float:
    if step < start:
        return 0.0
    if warmup <= 0:
        return target_lam
    return target_lam * min(1.0, (step - start + 1) / float(warmup))


def train_one(
    tag: str,
    model,
    is_echo2: bool,
    pools: Dict[str, ShardPool],
    val_fw: Tuple[torch.Tensor, torch.Tensor],
    val_fm: Tuple[torch.Tensor, torch.Tensor],
    out_dir: Path,
    *,
    steps: int,
    B: int,
    T: int,
    ga: int,
    lr_max: float,
    lr_min: float,
    warmup: int,
    eval_every: int,
    seed: int,
    jepa_lam: float,
    jepa_start: int,
    jepa_warmup: int,
) -> Dict[str, Any]:
    device = torch.device("cuda")
    model = model.to(device=device, dtype=torch.float32)
    jepa_cfg = JEPAConfig(mode="vicreg", horizons=(4, 8), proj_dim=256)
    jepa = HybridJEPAPredictor(model.config.d_model, jepa_cfg).to(device=device, dtype=torch.float32)
    params_all = list(model.parameters()) + list(jepa.parameters())
    opt = torch.optim.AdamW(params_all, lr=lr_max, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    rng = np.random.default_rng(seed)
    weights = [("fineweb", 0.65), ("cosmopedia", 0.20), ("finemath", 0.15)]
    dom_names = [w[0] for w in weights]
    dom_probs = [w[1] for w in weights]

    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    tok_per_step = B * T * ga
    print(f"\n========== TRAIN {tag} ({steps} steps = {steps * tok_per_step / 1e6:.1f}M tok) ==========", flush=True)

    for step in range(1, steps + 1):
        lr = wsd_lr(step, steps, warmup, lr_max, lr_min)
        for pg in opt.param_groups:
            pg["lr"] = lr
        lam = jepa_weight(step, jepa_lam, jepa_start, jepa_warmup)

        opt.zero_grad(set_to_none=True)
        p1_acc = p2_acc = jp_acc = 0.0
        for _ in range(ga):
            dom = dom_names[int(rng.choice(len(dom_names), p=dom_probs))]
            xb, yb = pools[dom].sample_batch(rng, B, T)
            xb = xb.to(device)
            yb = yb.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_echo2:
                    ce_loss, info, h_fin, _ = model.chunked_multipass_loss(
                        xb, yb, pass_weights=(0.15, 0.85), aux_subsample=0.125, checkpoint_mode="none"
                    )
                    p1_v, p2_v = info["p1_ce"], info["p2_ce"]
                else:
                    h_fin, pass_hs = model.forward_hidden(xb, return_pass_hiddens=True, checkpoint_mode="none")
                    y_flat = yb.reshape(-1)
                    l_fin = model._chunked_ce(h_fin.reshape(-1, model.config.d_model), y_flat)
                    p0_sel = model.norm_f(pass_hs[0].reshape(-1, model.config.d_model)[::8])
                    l_aux = model._chunked_ce(p0_sel, y_flat[::8])
                    ce_loss = 0.85 * l_fin + 0.15 * l_aux
                    p1_v, p2_v = float(l_aux.detach().item()), float(l_fin.detach().item())
                loss = ce_loss
                jp_val = 0.0
                if lam > 0.0:
                    jl, _ = jepa(h_fin.float())
                    loss = loss + lam * jl
                    jp_val = float(jl.detach().item())
            (loss / float(ga)).backward()
            p1_acc += p1_v / ga
            p2_acc += p2_v / ga
            jp_acc += jp_val / ga

        gn = float(torch.nn.utils.clip_grad_norm_(params_all, 1.0).item())
        opt.step()

        if step == 1 or step % 100 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            tps = (step * tok_per_step) / max(elapsed, 1e-6)
            print(
                f"[{tag} step {step:4d}/{steps} | {elapsed/60:5.1f}m] p2={p2_acc:.4f} p1={p1_acc:.4f} jepa={jp_acc:.3f} lr={lr:.2e} gn={gn:.2f} | {tps:,.0f} tok/s",
                flush=True,
            )

        if step % eval_every == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            fw_ppl = eval_val_ppl(model, val_fw[0], val_fw[1], device)
            fm_ppl = eval_val_ppl(model, val_fm[0], val_fm[1], device)
            rec = {
                "step": step,
                "tokens": step * tok_per_step,
                "elapsed_sec": round(elapsed, 1),
                "train_p2": round(p2_acc, 4),
                "train_p1": round(p1_acc, 4),
                "val_fineweb_ppl": fw_ppl,
                "val_finemath_ppl": fm_ppl,
                "tok_s": round((step * tok_per_step) / max(elapsed, 1e-6), 1),
            }
            history.append(rec)
            print(f"  [VAL {tag} step {step:4d}] fineweb_ppl={fw_ppl:.3f} | finemath_ppl={fm_ppl:.3f}", flush=True)

    # Save BF16 checkpoint
    ckpt_path = out_dir / f"{tag}_bf16.pt"
    sd_bf16 = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
    torch.save(sd_bf16, ckpt_path)
    model.config.to_json(out_dir / f"{tag}_config.json")
    del opt, jepa
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "params": model.count_params(),
        "kv_kb_per_tok_bf16": round(model.kv_cache_bytes_per_tok_bf16() / 1024.0, 2),
        "ckpt": str(ckpt_path),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "history": history,
    }


def eval_benchmarks_inline(model, tok, device: torch.device, label: str, max_len: int = 1024, bs: int = 16) -> Dict[str, Any]:
    import datasets

    model.eval()
    out: Dict[str, Any] = {"label": label}
    wt = eb.eval_wikitext2_dataset(
        model, tok, datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test"), device, max_len, bs, False, "bf16"
    )
    out["wikitext2_ppl"] = wt["ppl"]
    specs = [
        ("piqa", lambda: datasets.load_dataset("baber/piqa", split="validation"), eb.piqa_item, 50.0),
        ("arc_easy", lambda: datasets.load_dataset("allenai/ai2_arc", "ARC-Easy", split="test"), eb.arc_item, 25.0),
        ("sciq_sup", lambda: datasets.load_dataset("allenai/sciq", split="test"), eb.sciq_support_item, 25.0),
        ("sciq_nosup", lambda: datasets.load_dataset("allenai/sciq", split="test"), eb.sciq_nosupport_item, 25.0),
    ]
    cached_sciq = None
    for name, loader, fn, chance in specs:
        if name.startswith("sciq"):
            if cached_sciq is None:
                cached_sciq = loader()
            ds = cached_sciq
        else:
            ds = loader()
        r = eb.eval_mc_dataset(model, tok, name, ds, fn, device, chance, max_len, bs, False, "bf16")
        out[name] = {"acc": r["acc_pct"], "acc_norm": r["acc_norm_pct"]}
    lam = eb.eval_lambada_dataset(
        model, tok, datasets.load_dataset("EleutherAI/lambada_openai", "en", split="test"), device, max_len, bs, False, "bf16"
    )
    out["lambada"] = {"exact": lam["acc_pct"], "last_ppl": lam["last_word_ppl"]}
    print(f"  [EVAL {label}] wt2={out['wikitext2_ppl']} | piqa={out['piqa']['acc_norm']}% | arc_e={out['arc_easy']['acc']}% | sciq_s={out['sciq_sup']['acc_norm']}% | lam={out['lambada']['exact']}%", flush=True)
    return out


def run_echo2_autopsy(model: Echo2ForCausalLM, val_fw, val_fm, tok, device: torch.device) -> Dict[str, Any]:
    import datasets

    wt_ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    # Reuse wikitext2 token stream quickly with a thin wrapper for kwargs
    raw_text = "\n\n".join(x["text"] for x in wt_ds)
    wt_ids = tok.encode(raw_text, add_special_tokens=False)
    n_seq = min(24, (len(wt_ids) - 1025) // 1024)
    wt_x = torch.tensor([wt_ids[i * 1024 : (i + 1) * 1024] for i in range(n_seq)], dtype=torch.long)
    wt_y = torch.tensor([wt_ids[i * 1024 + 1 : (i + 1) * 1024 + 1] for i in range(n_seq)], dtype=torch.long)

    orig_p = int(model.config.loop_passes)
    lesions: List[Dict[str, Any]] = []
    cases = [
        ("full_pass2", 2, {}),
        ("pass1_only", 1, {}),
        ("zero_stp_right_pillar", 2, {"zero_stp": True}),
        ("zero_ca3_left_pillar", 2, {"zero_ca3": True}),
        ("zero_daat_gist", 2, {"zero_daat": True}),
    ]
    try:
        for name, passes, kw in cases:
            model.config.loop_passes = passes
            fw_p = eval_val_ppl(model, val_fw[0], val_fw[1], device, **kw)
            fm_p = eval_val_ppl(model, val_fm[0], val_fm[1], device, **kw)
            wt_p = eval_val_ppl(model, wt_x, wt_y, device, **kw)
            row = {"lesion": name, "fineweb_ppl": fw_p, "finemath_ppl": fm_p, "wt2_sample_ppl": wt_p}
            lesions.append(row)
            print(f"  [LESION {name:22s}] fw={fw_p:7.3f} | fm={fm_p:7.3f} | wt2={wt_p:7.3f}", flush=True)
    finally:
        model.config.loop_passes = orig_p

    pw = model.path_weights_dict()
    pw_sorted = sorted(pw.items(), key=lambda kv: kv[1], reverse=True)
    print("  [22-PATH TOP 8]", pw_sorted[:8], flush=True)
    print("  [22-PATH LOW 6]", pw_sorted[-6:], flush=True)
    return {"lesions": lesions, "path_weights": dict(pw_sorted)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus-dir", type=str, default="/data/biobrain_lm/stage2_corpus")
    p.add_argument("--out-dir", type=str, default="/data/biobrain_lm/runs/echo2_bakeoff")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr-max", type=float, default=6e-4)
    p.add_argument("--lr-min", type=float, default=6e-5)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-only", action="store_true", help="Skip training and run Stage 3 eval+autopsy on saved ckpts")
    p.add_argument("--only", type=str, default="both", choices=["both", "echo1", "echo2"])
    p.add_argument("--out-tag", type=str, default="echo2", help="Tag prefix for echo2 checkpoint & report")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = Path(args.corpus_dir)

    fw_paths = sorted(cdir.glob("fineweb_s2_*.bin"))
    cp_paths = sorted(cdir.glob("cosmopedia_s2_*.bin"))
    fm_paths = sorted(cdir.glob("finemath_s2_*.bin"))
    assert fw_paths and cp_paths and fm_paths, f"Missing shards in {cdir}"

    val_tail = 2_000_000
    pools = {
        "fineweb": ShardPool(fw_paths, reserve_tail_tokens=val_tail),
        "cosmopedia": ShardPool(cp_paths, reserve_tail_tokens=0),
        "finemath": ShardPool(fm_paths, reserve_tail_tokens=val_tail),
    }
    val_fw = build_val_seqs(fw_paths[-1], val_tail, 64, args.seq_len)
    val_fm = build_val_seqs(fm_paths[-1], val_tail, 64, args.seq_len)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    device = torch.device("cuda")

    report: Dict[str, Any] = {"args": vars(args), "runs": {}, "evals": {}}

    # Run 1: Echo-1 loop_150m
    if args.only in ("both", "echo1"):
        torch.manual_seed(args.seed)
        m1 = BioHybridForCausalLM(BioHybridConfig.from_preset("loop_150m"))
        if args.eval_only:
            sd1 = torch.load(out_dir / "echo1_150m_bf16.pt", map_location="cpu", weights_only=True)
            m1.load_state_dict(sd1, strict=True)
            del sd1
            m1 = m1.to(device=device, dtype=torch.bfloat16)
        else:
            report["runs"]["echo1"] = train_one(
                "echo1_150m", m1, False, pools, val_fw, val_fm, out_dir,
                steps=args.steps, B=args.batch_size, T=args.seq_len, ga=args.grad_accum,
                lr_max=args.lr_max, lr_min=args.lr_min, warmup=args.warmup,
                eval_every=args.eval_every, seed=args.seed, jepa_lam=0.025, jepa_start=300, jepa_warmup=200,
            )
            m1 = m1.to(dtype=torch.bfloat16)
        report["evals"]["echo1"] = eval_benchmarks_inline(m1, tok, device, "echo1_150m")
        del m1
        torch.cuda.empty_cache()

    # Run 2: Echo-2 etz_150m (bit-identical batch stream!)
    if args.only in ("both", "echo2"):
        tag2 = f"{args.out_tag}_150m"
        torch.manual_seed(args.seed)
        m2 = Echo2ForCausalLM(Echo2Config.from_preset("etz_150m"))
        if args.eval_only:
            sd2 = torch.load(out_dir / f"{tag2}_bf16.pt", map_location="cpu", weights_only=True)
            m2.load_state_dict(sd2, strict=True)
            del sd2
            m2 = m2.to(device=device, dtype=torch.bfloat16)
        else:
            report["runs"][args.out_tag] = train_one(
                tag2, m2, True, pools, val_fw, val_fm, out_dir,
                steps=args.steps, B=args.batch_size, T=args.seq_len, ga=args.grad_accum,
                lr_max=args.lr_max, lr_min=args.lr_min, warmup=args.warmup,
                eval_every=args.eval_every, seed=args.seed, jepa_lam=0.025, jepa_start=300, jepa_warmup=200,
            )
            m2 = m2.to(dtype=torch.bfloat16)
        report["evals"][args.out_tag] = eval_benchmarks_inline(m2, tok, device, tag2)
        print(f"\n=== Stage 3: {tag2} Autopsy (Causal Lesions + 22 Tree Paths) ===", flush=True)
        report[f"{args.out_tag}_autopsy"] = run_echo2_autopsy(m2, val_fw, val_fm, tok, device)
        del m2
        torch.cuda.empty_cache()

    rname = "bakeoff_report.json" if args.only == "both" else f"bakeoff_{args.out_tag}_report.json"
    out_path = out_dir / rname
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[Bakeoff] DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
