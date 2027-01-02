#!/usr/bin/env python3
"""Stage 1: Head-to-head speed & memory shootout — Echo-1 vs Echo-2 (150M & 1B)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM, Echo2Config, Echo2ForCausalLM, Echo2StaticDecoder


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def _peak_gb() -> float:
    return round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0


def bench_train_step(model, B: int, T: int, ckpt_mode: str, is_echo2: bool) -> Dict[str, Any]:
    device = torch.device("cuda")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), fused=True)
    x = torch.randint(0, model.config.vocab_size, (B, T), device=device)
    y = torch.randint(0, model.config.vocab_size, (B, T), device=device)
    _reset_peak()
    n_warm, n_timed = 2, 5
    t0 = 0.0
    for i in range(n_warm + n_timed):
        if i == n_warm:
            _sync()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_echo2:
                loss, _, _, _ = model.chunked_multipass_loss(x, y, pass_weights=(0.15, 0.85), checkpoint_mode=ckpt_mode)
            else:
                loss, _ = model.chunked_multipass_loss(x, y, pass_weights=(0.15, 0.85), aux_subsample=0.125, checkpoint_mode=ckpt_mode)
        loss.backward()
        opt.step()
    _sync()
    dt = (time.perf_counter() - t0) / n_timed
    peak = _peak_gb()
    del opt, x, y
    torch.cuda.empty_cache()
    return {"B": B, "T": T, "ckpt": ckpt_mode, "train_tok_s": round((B * T) / dt, 1), "step_ms": round(dt * 1000.0, 2), "peak_vram_gb": peak}


@torch.no_grad()
def bench_prefill(model, T: int) -> Dict[str, Any]:
    device = torch.device("cuda")
    model.eval()
    x = torch.randint(0, model.config.vocab_size, (1, T), device=device)
    _reset_peak()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model.forward_hidden(x)
    _sync()
    n_it = 5
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_it):
            _ = model.forward_hidden(x)
    _sync()
    dt = (time.perf_counter() - t0) / n_it
    return {"T": T, "prefill_tok_s": round(T / dt, 1), "ttft_ms": round(dt * 1000.0, 2), "peak_vram_gb": _peak_gb()}


@torch.no_grad()
def bench_decode_eager(model, ctx: int, gen_n: int = 64) -> Dict[str, Any]:
    device = torch.device("cuda")
    model.eval()
    prompt = torch.randint(0, model.config.vocab_size, (1, ctx), device=device)
    _reset_peak()
    # Warmup
    cw = model.init_cache(1, device=device, dtype=torch.bfloat16) if hasattr(model, "forward_step_static") else model.init_cache(1, device=device, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model.prefill_cache(prompt[:, :16], cw)
        tok = prompt[:, :1]
        for _ in range(4):
            _ = model.forward_step(tok, cw)
    _sync()

    if hasattr(model, "forward_step_static"):
        c = model.init_cache(1, max_cache_len=ctx + gen_n + 4, device=device, dtype=torch.bfloat16)
    else:
        c = model.init_cache(1, device=device, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model.prefill_cache(prompt, c)
        nxt = logits[:, -1:, :].float().argmax(dim=-1)
        _sync()
        t0 = time.perf_counter()
        for _ in range(gen_n - 1):
            logits = model.forward_step(nxt, c)
            nxt = logits[:, -1:, :].float().argmax(dim=-1)
    _sync()
    dt = time.perf_counter() - t0
    return {"ctx": ctx, "gen_n": gen_n, "eager_tok_s": round(gen_n / dt, 2), "ms_per_tok": round(dt * 1000.0 / gen_n, 2), "peak_vram_gb": _peak_gb()}


@torch.no_grad()
def bench_decode_compiled_echo2(model: Echo2ForCausalLM, ctx: int, gen_n: int = 64) -> Dict[str, Any]:
    device = torch.device("cuda")
    model.eval()
    clen = ctx + gen_n + 4
    prompt = torch.randint(0, model.config.vocab_size, (1, ctx), device=device)
    stp_slots = model._stp_slots()
    ca3_slots = model._ca3_slots()

    for mode in ("reduce-overhead", "default"):
        try:
            torch.compiler.reset()
            _reset_peak()
            step_fn = torch.compile(model.forward_step_static, mode=mode, fullgraph=False)
            c = model.init_cache(1, max_cache_len=clen, device=device, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model.prefill_cache(prompt, c)
                nxt = logits[:, -1:, :].float().argmax(dim=-1)
                stp_list = [c.stp_S[s] for s in stp_slots]
                hf_list = [c.scan_hf["chokhmah"], c.scan_hf["netzach"]]
                hs_list = [c.scan_hs["chokhmah"], c.scan_hs["netzach"]]
                k_list = [c.ca3_k[s] for s in ca3_slots]
                v_list = [c.ca3_v[s] for s in ca3_slots]
                dhf, dhs = c.daat_hf, c.daat_hs
                pos_base = ctx

                # Warmup compile
                for wi in range(5):
                    pt = torch.tensor([pos_base + wi], device=device, dtype=torch.long)
                    am = (torch.arange(clen, device=device) <= pt).view(1, 1, 1, clen)
                    logits, dhf, dhs, stp_list, hf_list, hs_list = step_fn(
                        nxt, pt, am, dhf, dhs, stp_list, hf_list, hs_list, k_list, v_list
                    )
                    nxt = logits[:, -1:, :].float().argmax(dim=-1)
                _sync()

                # Re-prefill cleanly & time pure decode
                c2 = model.init_cache(1, max_cache_len=clen, device=device, dtype=torch.bfloat16)
                logits = model.prefill_cache(prompt, c2)
                nxt = logits[:, -1:, :].float().argmax(dim=-1)
                stp_list = [c2.stp_S[s] for s in stp_slots]
                hf_list = [c2.scan_hf["chokhmah"], c2.scan_hf["netzach"]]
                hs_list = [c2.scan_hs["chokhmah"], c2.scan_hs["netzach"]]
                k_list = [c2.ca3_k[s] for s in ca3_slots]
                v_list = [c2.ca3_v[s] for s in ca3_slots]
                dhf, dhs = c2.daat_hf, c2.daat_hs
                _sync()
                t0 = time.perf_counter()
                for gi in range(gen_n):
                    pt = torch.tensor([ctx + gi], device=device, dtype=torch.long)
                    am = (torch.arange(clen, device=device) <= pt).view(1, 1, 1, clen)
                    logits, dhf, dhs, stp_list, hf_list, hs_list = step_fn(
                        nxt, pt, am, dhf, dhs, stp_list, hf_list, hs_list, k_list, v_list
                    )
                    nxt = logits[:, -1:, :].float().argmax(dim=-1)
                _sync()
                dt = time.perf_counter() - t0
            return {
                "mode": mode,
                "ctx": ctx,
                "gen_n": gen_n,
                "compiled_tok_s": round(gen_n / dt, 2),
                "ms_per_tok": round(dt * 1000.0 / gen_n, 2),
                "peak_vram_gb": _peak_gb(),
            }
        except Exception as e:
            last_err = f"{mode}: {type(e).__name__}: {str(e)[:200]}"
            print(f"  [compile {mode} fallback] {last_err}", flush=True)
    return {"error": last_err}


@torch.no_grad()
def bench_decode_static_echo2(model: Echo2ForCausalLM, ctx: int, gen_n: int = 64) -> Dict[str, Any]:
    device = torch.device("cuda")
    model.eval()
    clen = ctx + gen_n + 4
    prompt = torch.randint(0, model.config.vocab_size, (1, ctx), device=device)

    # First verify eager parity vs model.generate on a short prefix
    ref = model.generate(prompt[:, :16], max_new_tokens=8, temperature=0.0, eos_token_id=None)[:, 16:]

    results: Dict[str, Any] = {"ctx": ctx, "gen_n": gen_n}
    is_rocm = getattr(torch.version, "hip", None) is not None
    combos = (
        (("compiled_static", False, True),)
        if is_rocm
        else (
            ("cudagraph_eager", True, False),
            ("compiled_static", False, True),
            ("compiled_cudagraph", True, True),
        )
    )
    for label, use_graph, use_compile in combos:
        try:
            torch.compiler.reset()
            _reset_peak()
            dec = Echo2StaticDecoder(model, batch_size=1, max_cache_len=clen, device=device, dtype=torch.bfloat16)
            mode = dec.compile(use_cudagraph=use_graph, use_torch_compile=use_compile)
            # Parity check on same 16-tok prefix
            dec.prefill(prompt[:, :16])
            got = dec.decode(8)
            exact_match = bool(torch.equal(got, ref))
            # Timed decode
            dec.prefill(prompt)
            _sync()
            t0 = time.perf_counter()
            _ = dec.decode(gen_n)
            _sync()
            dt = time.perf_counter() - t0
            results[label] = {
                "mode": mode,
                "tok_s": round(gen_n / dt, 2),
                "ms_per_tok": round(dt * 1000.0 / gen_n, 2),
                "peak_vram_gb": _peak_gb(),
                "exact_match_ref": exact_match,
            }
            print(f"  [StaticDecoder {label:18s} ctx={ctx:4d}] {gen_n / dt:7.2f} tok/s ({dt * 1000 / gen_n:5.2f} ms/tok) | mode={mode} | match={exact_match} | vram={_peak_gb():.2f} GB", flush=True)
            del dec
            torch.cuda.empty_cache()
        except Exception as e:
            results[label] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            print(f"  [StaticDecoder {label:18s}] ERROR: {results[label]['error']}", flush=True)
    return results


def run_one(name: str, builder, is_echo2: bool, train_B: int, train_T: int, train_ckpt: str, prefill_T: int, decode_ctx: int, train_dtype=torch.float32) -> Dict[str, Any]:
    print(f"\n=== {name} ===", flush=True)
    device = torch.device("cuda")
    model = builder().to(device=device, dtype=train_dtype)
    params = model.count_params()
    kv_kb = round(model.kv_cache_bytes_per_tok_bf16() / 1024.0, 2)
    print(f"  params={params['total']/1e6:.2f}M (body={params['body']/1e6:.2f}M) | kv={kv_kb} KB/tok", flush=True)
    res: Dict[str, Any] = {"name": name, "params": params, "kv_kb_per_tok_bf16": kv_kb}

    res["train"] = bench_train_step(model, train_B, train_T, train_ckpt, is_echo2)
    print(f"  train: {res['train']}", flush=True)

    # Switch to BF16 weights for inference shootout
    model = model.to(dtype=torch.bfloat16).eval()
    torch.cuda.empty_cache()
    res["prefill"] = bench_prefill(model, prefill_T)
    print(f"  prefill: {res['prefill']}", flush=True)
    res["decode_eager"] = bench_decode_eager(model, decode_ctx, 64)
    print(f"  decode_eager: {res['decode_eager']}", flush=True)
    if is_echo2:
        long_ctx = min(2048, model.config.max_seq_len - 128)
        res["decode_static_ctx256"] = bench_decode_static_echo2(model, 256, 64)
        res["decode_static_long"] = bench_decode_static_echo2(model, long_ctx, 64)

    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    out_dir = Path("/data/biobrain_lm/runs/echo2_bakeoff")
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "models": [],
    }
    specs = [
        ("echo2_v21_etz_150m", lambda: Echo2ForCausalLM(Echo2Config.from_preset("etz_150m")), True, 4, 1024, "none", 1024, 256, torch.float32),
        ("echo2_v21_etz_1b", lambda: Echo2ForCausalLM(Echo2Config.from_preset("etz_1b")), True, 2, 1024, "block", 2048, 256, torch.bfloat16),
    ]
    for spec in specs:
        results["models"].append(run_one(*spec))
    out_path = out_dir / "speed_shootout_v21.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Shootout v2.1] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
