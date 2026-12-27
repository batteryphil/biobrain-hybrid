#!/usr/bin/env python3
"""Check live BC-250 Echo 1.0 PRIMAL training status & convert .vkbin checkpoints to PyTorch .pt."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

RUN_DIR = Path("/data/biobrain_lm/runs/echo1_primal_6b_bc250")
TEMPLATE_PT = Path("/data/biobrain_lm/runs/loop_150m_3b/latest_primal_q8.pt")


def show_status() -> None:
    svc = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=4", "user@10.42.0.250",
         "systemctl is-active bc250-echo1-train; "
         "sudo cat /sys/kernel/debug/dri/0/amdgpu_pm_info 2>/dev/null | grep -E 'average GPU|GPU Temperature'; "
         "cat /sys/class/drm/card0/device/mem_info_vram_used 2>/dev/null"],
        capture_output=True, text=True,
    )
    print("=== BC-250 Service & Hardware ===")
    print(svc.stdout.strip() or svc.stderr.strip())

    log_path = RUN_DIR / "train.log"
    if log_path.exists():
        lines = log_path.read_text(errors="replace").splitlines()
        print("\n=== Recent Training Log ===")
        for ln in lines[-10:]:
            print(" ", ln)

    metrics_path = RUN_DIR / "metrics.jsonl"
    if metrics_path.exists():
        mlines = [ln for ln in metrics_path.read_text().splitlines() if ln.strip()]
        if mlines:
            print("\n=== Recent Evals ===")
            for ln in mlines[-5:]:
                r = json.loads(ln)
                print(
                    f"  step={r['step']:,} ({r['tokens']/1e9:.3f}B) | "
                    f"val_p2={r['val_p2_ppl']:.2f} (Δ={r['val_loop_gain']:+.4f}) | "
                    f"math_p2={r['math_p2_ppl']:.2f} (Δ={r['math_loop_gain']:+.4f})"
                )

    ckpts = sorted(RUN_DIR.glob("*.vkbin"))
    if ckpts:
        print("\n=== Saved Checkpoints ===")
        for c in ckpts:
            print(f"  {c.name:30s} ({c.stat().st_size/1e6:.1f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, default=None, help="Convert a .vkbin file to PyTorch PRIMAL + BF16 .pt")
    args = p.parse_args()
    if args.export:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import ckpt_bridge
        out_primal = args.export.with_suffix(".primal_q8.pt")
        out_bf16 = args.export.with_suffix(".bf16.pt")
        ckpt_bridge.import_vkbin_to_pt(args.export, TEMPLATE_PT, out_primal, out_bf16)
    else:
        show_status()


if __name__ == "__main__":
    main()
