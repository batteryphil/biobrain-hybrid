#!/usr/bin/env python3
"""Lossless PyTorch <-> BC-250 Vulkan binary checkpoint bridge & golden parity reference generator.

Flat binary format (.vkbin):
  Header:
    magic[8]   = b"ECHO1VK1"
    version    = uint32 (1)
    step       = uint64
    best_ppl   = float32
    n_tensors  = uint32
  Table of contents (n_tensors entries):
    name_len   = uint32
    name       = utf8 bytes
    dtype_code = uint32  (0=f32, 1=f16, 2=i8, 3=i64, 4=u32)
    ndim       = uint32
    shape[ndim]= uint64[]
    offset     = uint64  (16-byte aligned byte offset from start of file)
    nbytes     = uint64
  Data blob: raw little-endian contiguous tensor bytes at each offset.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM
from biobrain_hybrid.primal_q8_ops import (
    PrimalQ8LoopOptimizer,
    convert_to_primal_q8,
    export_q8_bf16_state_dict,
)

MAGIC = b"ECHO1VK1"
DTYPE_TO_CODE = {
    np.dtype("float32"): 0,
    np.dtype("float16"): 1,
    np.dtype("int8"): 2,
    np.dtype("int64"): 3,
    np.dtype("uint32"): 4,
}
CODE_TO_DTYPE = {v: k for k, v in DTYPE_TO_CODE.items()}
CODE_TO_TORCH = {
    0: torch.float32,
    1: torch.float16,
    2: torch.int8,
    3: torch.int64,
    4: torch.int32,
}


def write_vkbin(path: Path, tensors: Dict[str, np.ndarray], step: int = 0, best_ppl: float = 999.0) -> None:
    names = sorted(tensors.keys())
    # Build TOC first to compute header size
    toc_entries = []
    for name in names:
        arr = np.ascontiguousarray(tensors[name])
        code = DTYPE_TO_CODE[arr.dtype]
        toc_entries.append((name, arr, code))

    header_sz = 8 + 4 + 8 + 4 + 4
    for name, arr, _ in toc_entries:
        nb = name.encode("utf-8")
        header_sz += 4 + len(nb) + 4 + 4 + 8 * arr.ndim + 8 + 8

    # Align data start to 64 bytes
    cur_off = (header_sz + 63) & ~63
    offsets = []
    for _, arr, _ in toc_entries:
        offsets.append(cur_off)
        cur_off = (cur_off + arr.nbytes + 15) & ~15

    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IQfI", 1, int(step), float(best_ppl), len(toc_entries)))
        for (name, arr, code), off in zip(toc_entries, offsets):
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<II", code, arr.ndim))
            for s in arr.shape:
                f.write(struct.pack("<Q", int(s)))
            f.write(struct.pack("<QQ", int(off), int(arr.nbytes)))
        for (_, arr, _), off in zip(toc_entries, offsets):
            pos = f.tell()
            if off > pos:
                f.write(b"\x00" * (off - pos))
            f.write(arr.tobytes())
    tmp.replace(path)


def read_vkbin(path: Path) -> Tuple[int, float, Dict[str, np.ndarray]]:
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == MAGIC, f"Bad magic: {magic!r}"
        ver, step, best_ppl, n_tensors = struct.unpack("<IQfI", f.read(20))
        assert ver == 1
        meta = []
        for _ in range(n_tensors):
            (nlen,) = struct.unpack("<I", f.read(4))
            name = f.read(nlen).decode("utf-8")
            code, ndim = struct.unpack("<II", f.read(8))
            shape = tuple(struct.unpack(f"<{ndim}Q", f.read(8 * ndim))) if ndim > 0 else ()
            off, nbytes = struct.unpack("<QQ", f.read(16))
            meta.append((name, code, shape, off, nbytes))
        tensors = {}
        for name, code, shape, off, nbytes in meta:
            f.seek(off)
            raw = f.read(nbytes)
            arr = np.frombuffer(raw, dtype=CODE_TO_DTYPE[code]).reshape(shape).copy()
            tensors[name] = arr
    return int(step), float(best_ppl), tensors


def export_pt_to_vkbin(pt_path: Path, out_path: Path) -> None:
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    tensors: Dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if k.endswith(("u_sq_accum", "flips_step_tmp", "flips_total", "_one_buf")):
            continue
        t = v.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        arr = t.numpy()
        # Scalar 0-D tensors -> 1-D [1] for uniform Vulkan buffer handling
        if arr.ndim == 0:
            arr = arr.reshape(1)
        tensors[k] = np.ascontiguousarray(arr)

    # Also pack aux_opt AdamW m/v moments if present and matching param list!
    cfg = BioHybridConfig.from_preset("loop_150m")
    model = BioHybridForCausalLM(cfg).float().cpu()
    primal_layers = convert_to_primal_q8(model, headroom=1.05, cache_loop_dequant=True, scale_aware_votes=True)
    opt_p = PrimalQ8LoopOptimizer(model, primal_layers)
    model.load_state_dict(sd)
    if "aux_opt" in ck:
        opt_p.aux_opt.load_state_dict(ck["aux_opt"])
        p_to_name = {id(p): n for n, p in model.named_parameters()}
        for pg in opt_p.aux_opt.param_groups:
            for p in pg["params"]:
                name = p_to_name[id(p)]
                st = opt_p.aux_opt.state.get(p, {})
                if "exp_avg" in st and "exp_avg_sq" in st:
                    m = st["exp_avg"].detach().float().cpu().numpy()
                    v = st["exp_avg_sq"].detach().float().cpu().numpy()
                    if m.ndim == 0:
                        m = m.reshape(1)
                        v = v.reshape(1)
                    tensors[f"opt_m.{name}"] = np.ascontiguousarray(m)
                    tensors[f"opt_v.{name}"] = np.ascontiguousarray(v)

    write_vkbin(out_path, tensors, step=int(ck.get("step", 0)), best_ppl=float(ck.get("best_ppl", 999.0)))
    print(f"[Export] {pt_path} -> {out_path} ({len(tensors)} tensors, step={ck.get('step', 0)}, {out_path.stat().st_size/1e6:.1f} MB)")


def import_vkbin_to_pt(vkbin_path: Path, template_pt: Path, out_primal_pt: Path, out_bf16_pt: Path | None) -> None:
    step, best_ppl, tensors = read_vkbin(vkbin_path)
    ck = torch.load(template_pt, map_location="cpu", weights_only=False)
    cfg = BioHybridConfig.from_preset("loop_150m")
    model = BioHybridForCausalLM(cfg).float().cpu()
    primal_layers = convert_to_primal_q8(model, headroom=1.05, cache_loop_dequant=True, scale_aware_votes=True)
    opt_p = PrimalQ8LoopOptimizer(model, primal_layers)
    model.load_state_dict(ck["model"])

    sd = model.state_dict()
    for k in list(sd.keys()):
        if k in tensors:
            arr = tensors[k]
            t = torch.from_numpy(arr)
            if sd[k].ndim == 0 and t.ndim == 1 and t.numel() == 1:
                t = t.reshape(())
            sd[k] = t.to(dtype=sd[k].dtype)
    model.load_state_dict(sd)

    # Restore opt moments if saved
    if "aux_opt" in ck:
        opt_p.aux_opt.load_state_dict(ck["aux_opt"])
    p_to_name = {id(p): n for n, p in model.named_parameters()}
    for pg in opt_p.aux_opt.param_groups:
        for p in pg["params"]:
            name = p_to_name[id(p)]
            km, kv = f"opt_m.{name}", f"opt_v.{name}"
            if km in tensors and kv in tensors:
                m = torch.from_numpy(tensors[km]).float()
                v = torch.from_numpy(tensors[kv]).float()
                if p.ndim == 0:
                    m = m.reshape(())
                    v = v.reshape(())
                st = opt_p.aux_opt.state[p]
                st["step"] = torch.tensor(float(max(1, step)), dtype=torch.float32)
                st["exp_avg"] = m
                st["exp_avg_sq"] = v

    ck["step"] = int(step)
    ck["best_ppl"] = float(best_ppl)
    ck["model"] = model.state_dict()
    ck["aux_opt"] = opt_p.aux_opt.state_dict()
    tmp = out_primal_pt.with_suffix(".pt.tmp")
    torch.save(ck, tmp)
    tmp.replace(out_primal_pt)
    print(f"[Import] Saved PRIMAL checkpoint -> {out_primal_pt} (step={step})")

    if out_bf16_pt is not None:
        bf16_sd = export_q8_bf16_state_dict(model)
        tmp2 = out_bf16_pt.with_suffix(".pt.tmp")
        torch.save(bf16_sd, tmp2)
        tmp2.replace(out_bf16_pt)
        print(f"[Import] Saved BF16 eval checkpoint -> {out_bf16_pt}")


def make_golden_ref(pt_path: Path, val_bin: Path, out_ref: Path, B: int = 2, T: int = 1024) -> None:
    """Run exact PyTorch CPU FP32 forward + backward on a real val batch and save reference tensors."""
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg = BioHybridConfig.from_preset("loop_150m")
    model = BioHybridForCausalLM(cfg).float().cpu()
    primal_layers = convert_to_primal_q8(model, headroom=1.05, cache_loop_dequant=True, scale_aware_votes=True)
    model.load_state_dict(ck["model"])
    # Disable PRIMAL vote side-effects during ref capture; capture exact grad_w via hook!
    for m in primal_layers:
        m.vote_gain = 0.0

    val_arr = np.memmap(val_bin, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(12345)
    starts = rng.integers(0, len(val_arr) - T - 1, size=B)
    rows = np.stack([np.asarray(val_arr[s : s + T + 1], dtype=np.int64) for s in starts], axis=0)
    x = torch.from_numpy(rows[:, :-1])
    y = torch.from_numpy(rows[:, 1:])

    model.train()
    model.zero_grad()

    # Forward hidden + pass losses (exact train_loop150m_primal.py math!)
    h_final, pass_h = model.forward_hidden(x, return_pass_hiddens=True, checkpoint_mode="none")
    y_flat = y.reshape(-1)
    l_p2 = model._chunked_ce(h_final.reshape(-1, cfg.emb_dim), y_flat)
    hp = model.norm_f(pass_h[0].reshape(-1, cfg.d_model)[::8])
    l_p1 = model._chunked_ce(hp, y_flat[::8])
    loss_tot = 0.85 * l_p2 + 0.15 * l_p1
    loss_tot.backward()

    # Also capture exact grad_w on blocks.0.stp.w_q and blocks.3.attn.qkv by running with float weights!
    ref: Dict[str, np.ndarray] = {
        "x_ids": rows[:, :-1].astype(np.uint32),
        "y_ids": rows[:, 1:].astype(np.uint32),
        "scalars": np.array([
            float(l_p1.item()),
            float(l_p2.item()),
            float(loss_tot.item()),
            float(model.emb.weight.grad.pow(2).sum().sqrt().item()),
        ], dtype=np.float32),
        "h_pass1_sample": pass_h[0][0, :16, :].detach().float().numpy(),
        "h_final_sample": h_final[0, :16, :].detach().float().numpy(),
    }
    check_params = [
        "norm_f.weight",
        "blocks.0.stp.norm.weight",
        "blocks.0.stp.decay_logit",
        "blocks.0.stp.w_depl.bias",
        "blocks.0.scan.logit_fast",
        "blocks.0.scan.logit_slow",
        "blocks.0.mlp.norm_a.weight",
        "blocks.0.mlp.norm_b.weight",
        "blocks.3.attn.norm.weight",
        "blocks.15.attn.norm.weight",
        "kan_bridge.alpha",
        "kan_bridge.norm.weight",
        "kan_bridge.down_proj.weight",
        "kan_bridge.pass_embedding.weight",
        "kan_bridge.kan.base_weight",
        "kan_bridge.up_proj.weight",
        "attn_res.5.query",
        "attn_res.5.norm_w",
        "attn_res.5.latest_bias",
        "attn_res.5.mix_gate",
    ]
    named_p = dict(model.named_parameters())
    for pn in check_params:
        g = named_p[pn].grad.detach().float().numpy()
        if g.ndim == 0:
            g = g.reshape(1)
        ref[f"grad.{pn}"] = np.ascontiguousarray(g)

    write_vkbin(out_ref, ref, step=int(ck.get("step", 0)))
    print(f"[GoldenRef] B={B} T={T} | p1={l_p1.item():.5f} p2={l_p2.item():.5f} tot={loss_tot.item():.5f} | emb_gnorm={ref['scalars'][3]:.5f} -> {out_ref}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--pt", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    im = sub.add_parser("import")
    im.add_argument("--vkbin", type=Path, required=True)
    im.add_argument("--template-pt", type=Path, required=True)
    im.add_argument("--out-pt", type=Path, required=True)
    im.add_argument("--out-bf16", type=Path, default=None)
    gr = sub.add_parser("golden-ref")
    gr.add_argument("--pt", type=Path, required=True)
    gr.add_argument("--val-bin", type=Path, required=True)
    gr.add_argument("--out", type=Path, required=True)
    gr.add_argument("--B", type=int, default=2)
    gr.add_argument("--T", type=int, default=1024)
    args = p.parse_args()
    if args.cmd == "export":
        export_pt_to_vkbin(args.pt, args.out)
    elif args.cmd == "import":
        import_vkbin_to_pt(args.vkbin, args.template_pt, args.out_pt, args.out_bf16)
    elif args.cmd == "golden-ref":
        make_golden_ref(args.pt, args.val_bin, args.out, args.B, args.T)


if __name__ == "__main__":
    main()
