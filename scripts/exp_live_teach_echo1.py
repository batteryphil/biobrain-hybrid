#!/usr/bin/env python3
"""Live experiment on Echo 1.0 (3B) testing:
  1. 24-stage Pass 1 -> FastKAN Bridge -> Pass 2 Logit-Lens trace + kan_bridge breakpoint
  2. Direct closed-form MEMIT fact teaching (before/after generation, margin push, general KL)
  3. Nullspace-protected low-rank surgical teaching on SciQ (strictly disjoint train vs held-out test)
     with exact paired McNemar p-value, general-text KL, and 3 norm-matched random controls.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biobrain_hybrid.live_weights import BioBrainLiveSession  # noqa: E402


def _format_sciq_item(row: dict) -> dict:
    q = row["question"].strip()
    prompt = f"Question: {q}\nAnswer:"
    choices = [
        " " + row["correct_answer"].strip(),
        " " + row["distractor1"].strip(),
        " " + row["distractor2"].strip(),
        " " + row["distractor3"].strip(),
    ]
    return {"prompt": prompt, "choices": choices, "label": 0}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="/data/biobrain_lm/runs/loop_150m_3b/final_3B_bf16.pt")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--n-train", type=int, default=24)
    p.add_argument("--n-heldout", type=int, default=60)
    args = p.parse_args()

    t0 = time.time()
    sess = BioBrainLiveSession.from_checkpoint(args.ckpt, device=args.device, dtype=args.dtype)
    print(f"[LOAD] {sess.label} on {sess.device} ({sess.dtype}) in {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 1. 24-Stage Pass 1 -> FastKAN Bridge -> Pass 2 Trace + Breakpoint
    # ------------------------------------------------------------------
    tr_prompt = "The chemical symbol for gold on the periodic table is"
    tr = sess.trace_forward(tr_prompt, top_k=3)
    tr_no_bridge = sess.trace_forward(tr_prompt, top_k=3, interventions={"kan_bridge_p1": {"op": "skip_delta"}})
    print("\n=== 1. 24-STAGE TRACE (Pass 1 -> FastKAN Bridge -> Pass 2 -> Coda) ===")
    for s in tr["stages"]:
        if s["stage"] in ("pre.L3", "p1.L7", "p1.L11", "kan_bridge_p1", "p2.L7", "p2.L11", "coda.L15"):
            top1 = s["top"][0]
            print(f"  {s['stage']:15s} ||h||={s['norm']:6.2f} ||dh||={s['delta_norm']:6.2f} ent={s['entropy']:5.2f} top1={top1['token']!r} ({100*top1['prob']:.1f}%)")
    nb_last = tr_no_bridge["stages"][-1]["top"][0]
    ok_last = tr["stages"][-1]["top"][0]
    print(f"  Breakpoint test (skip kan_bridge_p1): normal={ok_last['token']!r} ({100*ok_last['prob']:.1f}%) vs skipped={nb_last['token']!r} ({100*nb_last['prob']:.1f}%)")

    # ------------------------------------------------------------------
    # 2. Direct Closed-Form MEMIT Fact Teaching (3 concrete facts)
    # ------------------------------------------------------------------
    facts = [
        {"prompt": "Question: What is the chemical symbol for gold?\nAnswer:", "target": " Au", "wrong": " Ag"},
        {"prompt": "Question: What is the capital city of Australia?\nAnswer:", "target": " Canberra", "wrong": " Sydney"},
        {"prompt": "Question: Which planet is known as the Red Planet?\nAnswer:", "target": " Mars", "wrong": " Venus"},
    ]
    print("\n=== 2. DIRECT CLOSED-FORM MEMIT TEACHING (3 facts, zero full backprop) ===")
    before_gens = [sess.generate_text(f["prompt"], max_new_tokens=10) for f in facts]
    mres = sess.teach_facts_memit(facts=facts, layers=(12, 13, 14, 15), reg_lambda=5000.0, v_steps=30, v_lr=0.35, max_v_norm=12.0)
    after_gens = [sess.generate_text(f["prompt"], max_new_tokens=10) for f in facts]
    for f, bg, ag, bm, am in zip(facts, before_gens, after_gens, mres["before_margins"], mres["after_margins"]):
        print(f"  Fact -> {f['target'].strip():10s} | margin: {bm:+.2f} -> {am:+.2f} | before={bg.strip()[:30]!r} | after={ag.strip()[:30]!r}")
    print(f"  Mean margin push: {mres['mean_push']:+.3f} | General Ref KL: {mres['ref_kl']['mean_kl']:.5f} (top-1 flip: {mres['ref_kl']['top1_flip_pct']}%)")
    sess.restore_all()

    # ------------------------------------------------------------------
    # 3. Honest Held-Out Benchmark Teaching Test (SciQ No-Support)
    # ------------------------------------------------------------------
    print("\n=== 3. HELD-OUT BENCHMARK SUBSPACE TEACHING (SciQ No-Support + Norm-Matched Controls) ===")
    from datasets import load_dataset

    ds_train = load_dataset("allenai/sciq", split=f"train[:{args.n_train}]")
    ds_test = load_dataset("allenai/sciq", split=f"test[:{args.n_heldout}]")
    train_items = [_format_sciq_item(r) for r in ds_train]
    heldout_items = [_format_sciq_item(r) for r in ds_test]

    best = None
    for rel_step in (0.008, 0.015, 0.025):
        sess.restore_all()
        sres = sess.teach_benchmark_subspace(
            train_items=train_items,
            layers=(12, 13, 14, 15),
            rank=8,
            rel_step=rel_step,
            nullspace_k=64,
            include_kan_bridge=True,
        )
        ctrl = sess.verify_current_edit_with_controls(heldout_items, n_random=3, seed=42)
        print(
            f"  rel_step={rel_step:.3f}: orig={ctrl['original']['acc_norm_pct']:5.2f}% -> "
            f"edit={ctrl['edited']['acc_norm_pct']:5.2f}% (d={ctrl['paired_delta']['acc_norm_delta_pct']:+.2f}%, "
            f"gained={ctrl['paired_delta']['gained']}/lost={ctrl['paired_delta']['lost']}, p={ctrl['paired_delta']['mcnemar_p']:.4f}) | "
            f"rand_mean={ctrl['random_mean_acc_norm_pct']:5.2f}% | KL={ctrl['edited']['mean_kl']:.5f} (rand_KL={ctrl['random_mean_kl']:.5f})",
            flush=True,
        )
        if best is None or ctrl["edited"]["acc_norm_pct"] > best["ctrl"]["edited"]["acc_norm_pct"]:
            best = {"rel_step": rel_step, "sres": sres, "ctrl": ctrl}

    sess.restore_all()
    print(f"\n[DONE] Total wall: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
