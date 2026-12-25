"""Shadowless 256-level V3_Q8_0 Error-Feedback PRIMAL ops for BioBrain-Hybrid.

Ports Phil's proven VAULT-v3-PRIMAL (`V3_Q8_0`, QK=32 `int8` weights + `fp16` block scales
+ `int8` vote accumulator = 2.0625 B/param, zero shadow weights, zero body AdamW states)
with fused RDNA4 Triton kernels, looped-core dequant caching, virtual-weight-invariant
scale rebalancing, and unbiased stochastic-rounded leaky vote decay.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

QK = 32
DEQUANT_BLOCK_B = 128
DEQUANT_NUM_WARPS = 4
VOTE_BLOCK_N = 64
VOTE_NUM_WARPS = 8


@triton.jit
def _dequant_q8_g32_kernel(
    q_ptr,
    d_ptr,
    out_ptr,
    n_blocks,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    b_offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask_b = b_offs < n_blocks
    d = tl.load(d_ptr + b_offs, mask=mask_b, other=0.0).to(tl.float32)
    elem_offs = b_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
    q = tl.load(q_ptr + elem_offs, mask=mask_b[:, None], other=0).to(tl.float32)
    w = (q * d[:, None]).to(tl.bfloat16)
    tl.store(out_ptr + elem_offs, w, mask=mask_b[:, None])


@triton.jit
def _q8_vote_accumulate_kernel(
    gw_ptr,
    d_ptr,
    d_rms_ptr,
    vb_ptr,
    u_sq_ptr,
    vote_scale_ptr,
    vote_clip,
    seed,
    N,
    K_blk,
    SCALE_AWARE: tl.constexpr,
    DO_RMS: tl.constexpr,
    DO_VOTE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    K = K_blk * 32
    n_offs = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = pk * 32 + tl.arange(0, 32)
    mask_n = n_offs < N
    offs = n_offs[:, None] * K + k_offs[None, :]

    gw = tl.load(gw_ptr + offs, mask=mask_n[:, None], other=0.0).to(tl.float32)
    if SCALE_AWARE:
        d_val = tl.load(d_ptr + n_offs * K_blk + pk, mask=mask_n, other=1.0).to(tl.float32)
        d_rms = tl.load(d_rms_ptr)
        inv_s = tl.clamp(d_rms / tl.maximum(d_val, 1e-6), 0.25, 2.5)
        u = -gw * inv_s[:, None]
    else:
        u = -gw

    finite = (u == u) & (tl.abs(u) < 1e12)
    u = tl.where(finite & mask_n[:, None], u, 0.0)

    if DO_RMS:
        u_sq = tl.sum(u * u)
        tl.atomic_add(u_sq_ptr + ((pn + pk) & 63), u_sq)

    if DO_VOTE:
        v_scale = tl.load(vote_scale_ptr)
        raw_v = tl.clamp(u * v_scale, -vote_clip, vote_clip)
        u_rand = tl.rand(seed, offs.to(tl.uint32))
        vi = tl.floor(raw_v + u_rand).to(tl.int32)
        vb_old = tl.load(vb_ptr + offs, mask=mask_n[:, None], other=0).to(tl.int32)
        vb_new = tl.maximum(tl.minimum(vb_old + vi, 127), -127).to(tl.int8)
        tl.store(vb_ptr + offs, vb_new, mask=mask_n[:, None])


@triton.jit
def _q8_commit_votes_kernel(
    q_ptr,
    vb_ptr,
    flip_slots_ptr,
    n_elems,
    th,
    max_stride,
    decay,
    wd,
    seed,
    DO_EF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems

    v = tl.load(vb_ptr + offs, mask=mask, other=0).to(tl.int32)
    q = tl.load(q_ptr + offs, mask=mask, other=0).to(tl.int32)

    fired = ((v >= th) | (v <= -th)) & mask
    sgn = tl.where(v > 0, 1, -1)
    stride = tl.minimum(tl.maximum(tl.abs(v) // th, 1), max_stride)
    dq = tl.where(fired, sgn * stride, 0)
    q_new = tl.maximum(tl.minimum(q + dq, 127), -127)

    if DO_EF:
        v_next = tl.where(fired, v - dq * th, v)
    else:
        v_next = tl.where(fired, 0, v)

    if wd > 0.0:
        u_r1 = tl.rand(seed, offs.to(tl.uint32))
        wd_f = -(q_new.to(tl.float32) * (1.0 / 127.0)) * wd
        wd_i = tl.floor(wd_f + u_r1).to(tl.int32)
        v_next = tl.maximum(tl.minimum(v_next + wd_i, 127), -127)

    if decay < 1.0:
        u_r2 = tl.rand(seed + 13, offs.to(tl.uint32))
        v_next = tl.floor(v_next.to(tl.float32) * decay + u_r2).to(tl.int32)
        v_next = tl.maximum(tl.minimum(v_next, 127), -127)

    tl.store(q_ptr + offs, q_new.to(tl.int8), mask=mask)
    tl.store(vb_ptr + offs, v_next.to(tl.int8), mask=mask)

    n_flips = tl.sum(fired.to(tl.int32))
    if n_flips > 0:
        tl.atomic_add(flip_slots_ptr + (pid & 63), n_flips)


def _dequant_q8_bf16(q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    out_f, in_f = q.shape
    if q.is_cuda:
        n_blocks = (out_f * in_f) // QK
        w = torch.empty((out_f, in_f), device=q.device, dtype=torch.bfloat16)
        _dequant_q8_g32_kernel[(triton.cdiv(n_blocks, DEQUANT_BLOCK_B),)](
            q, d, w, n_blocks, BLOCK_B=DEQUANT_BLOCK_B, num_warps=DEQUANT_NUM_WARPS
        )
        return w
    return (q.view(out_f, in_f // QK, QK).float() * d.float().unsqueeze(-1)).reshape(out_f, in_f).to(torch.bfloat16)


@torch.no_grad()
def _accumulate_q8_votes(mod: "PrimeQ8Linear", grad_w: torch.Tensor) -> None:
    if mod.vote_gain <= 0.0:
        return
    out_f, in_f = mod.out_features, mod.in_features
    n_grp = in_f // QK
    if grad_w.is_cuda:
        if not grad_w.is_contiguous():
            grad_w = grad_w.contiguous()
        if mod.scale_aware_votes:
            d_rms = mod.d.float().clamp(min=1e-6).pow(2).mean().sqrt().clamp(min=1e-6)
        else:
            d_rms = mod._one_buf
        mod.u_sq_accum.zero_()
        mod._rng_step = (mod._rng_step + 1) & 0x7FFFFFFF
        grid = (triton.cdiv(out_f, VOTE_BLOCK_N), n_grp)
        _q8_vote_accumulate_kernel[grid](
            grad_w, mod.d, d_rms, mod.vote_buf, mod.u_sq_accum,
            mod._one_buf, mod.vote_clip, mod._rng_step,
            out_f, n_grp,
            SCALE_AWARE=mod.scale_aware_votes, DO_RMS=True, DO_VOTE=False,
            BLOCK_N=VOTE_BLOCK_N, num_warps=VOTE_NUM_WARPS,
        )
        u_rms = (mod.u_sq_accum.sum() * (1.0 / float(out_f * in_f))).sqrt().clamp(min=1e-12)
        vote_scale = mod.vote_gain / u_rms
        _q8_vote_accumulate_kernel[grid](
            grad_w, mod.d, d_rms, mod.vote_buf, mod.u_sq_accum,
            vote_scale, mod.vote_clip, mod._rng_step + 7,
            out_f, n_grp,
            SCALE_AWARE=mod.scale_aware_votes, DO_RMS=False, DO_VOTE=True,
            BLOCK_N=VOTE_BLOCK_N, num_warps=VOTE_NUM_WARPS,
        )
    else:
        g = grad_w.float()
        if mod.scale_aware_votes:
            d_f = mod.d.float().clamp(min=1e-6)
            d_rms = d_f.pow(2).mean().sqrt().clamp(min=1e-6)
            inv_s = (d_rms / d_f).clamp(0.25, 2.5)
            u = -(g.view(out_f, n_grp, QK) * inv_s.unsqueeze(-1)).reshape(out_f, in_f)
        else:
            u = -g
        u = torch.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
        u_rms = u.pow(2).mean().sqrt().clamp(min=1e-12)
        raw_v = (u * (mod.vote_gain / u_rms)).clamp(-mod.vote_clip, mod.vote_clip)
        fl = torch.floor(raw_v)
        vi = (fl + (torch.rand_like(fl) < (raw_v - fl)).to(torch.float32)).to(torch.int16)
        mod.vote_buf.copy_((mod.vote_buf.to(torch.int16) + vi).clamp(-127, 127).to(torch.int8))


class _PrimeQ8STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, mod: "PrimeQ8Linear") -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, mod.in_features)
        x_dt = x_2d if (x_2d.dtype == torch.bfloat16 or not x_2d.is_cuda) else x_2d.to(torch.bfloat16)
        if x_dt.is_cuda:
            if mod._cache_active and mod._w_bf16_cache is not None:
                w = mod._w_bf16_cache
            else:
                w = _dequant_q8_bf16(mod.q, mod.d)
                if mod._cache_active:
                    mod._w_bf16_cache = w
        else:
            w = mod.dequant_float().to(x_dt.dtype)
        y = torch.matmul(x_dt, w.t())
        ctx.save_for_backward(x_dt)
        ctx.orig_shape = orig_shape
        ctx.mod = mod
        return y.reshape(*orig_shape[:-1], mod.out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x_dt,) = ctx.saved_tensors
        mod: PrimeQ8Linear = ctx.mod
        go_2d = grad_out.reshape(-1, mod.out_features)
        if go_2d.dtype != x_dt.dtype:
            go_2d = go_2d.to(x_dt.dtype)
        if x_dt.is_cuda:
            if mod._cache_active and mod._w_bf16_cache is not None:
                w = mod._w_bf16_cache
            else:
                w = _dequant_q8_bf16(mod.q, mod.d)
        else:
            w = mod.dequant_float().to(x_dt.dtype)
        grad_x = torch.matmul(go_2d, w).reshape(ctx.orig_shape)
        if mod.vote_gain > 0.0:
            grad_w = torch.matmul(go_2d.t(), x_dt)
            _accumulate_q8_votes(mod, grad_w)
            del grad_w
        return grad_x, None


class PrimeQ8Linear(nn.Module):
    """Shadowless 256-level V3_Q8_0 (QK=32 int8 q + fp16 d + int8 vote_buf) Linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        vote_gain: float = 1.0,
        vote_clip: float = 16.0,
        scale_aware_votes: bool = True,
        cache_loop_dequant: bool = True,
        headroom: float = 1.05,
        init_weight: Optional[torch.Tensor] = None,
        init_std: float = 0.02,
    ):
        super().__init__()
        assert in_features % QK == 0, f"in_features ({in_features}) must be divisible by {QK}"
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = QK
        self.vote_gain = float(vote_gain)
        self.vote_clip = float(vote_clip)
        self.scale_aware_votes = bool(scale_aware_votes)
        self.cache_loop_dequant = bool(cache_loop_dequant)
        self.is_loop_layer = False
        self.loop_passes = 1

        self.register_buffer("q", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("d", torch.full((out_features, in_features // QK), 1e-4, dtype=torch.float16))
        self.register_buffer("vote_buf", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("u_sq_accum", torch.zeros(64, dtype=torch.float32))
        self.register_buffer("flips_step_tmp", torch.zeros(64, dtype=torch.int32))
        self.register_buffer("flips_total", torch.zeros((), dtype=torch.int64))
        self.register_buffer("_one_buf", torch.ones((), dtype=torch.float32))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        with torch.no_grad():
            if init_weight is None:
                w = torch.empty((out_features, in_features), dtype=torch.float32)
                nn.init.normal_(w, mean=0.0, std=init_std)
            else:
                w = init_weight.detach().float()
            self.load_from_float_weight(w, headroom=headroom)

        self._rng_step = 29
        self._cmt_step = 131
        self._cache_active = False
        self._defer_active = False
        self._w_bf16_cache: Optional[torch.Tensor] = None

    @torch.no_grad()
    def load_from_float_weight(
        self, weight: torch.Tensor, headroom: float = 1.05, min_d: float = 1e-5
    ) -> None:
        assert weight.shape == (self.out_features, self.in_features)
        w = weight.detach().float()
        blk = w.reshape(self.out_features, self.in_features // QK, QK)
        blk_max = blk.abs().amax(dim=-1) * float(headroom)
        d_fp16 = (blk_max / 127.0).clamp(min=min_d).to(torch.float16)
        q_init = torch.round(blk / d_fp16.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        self.d.copy_(d_fp16.to(self.d.device))
        self.q.copy_(q_init.reshape(self.out_features, self.in_features).to(self.q.device))
        self.vote_buf.zero_()

    def dequant_float(self) -> torch.Tensor:
        blk = self.q.view(self.out_features, self.in_features // QK, QK).float()
        return (blk * self.d.float().unsqueeze(-1)).reshape(self.out_features, self.in_features)

    def dequant_bf16(self) -> torch.Tensor:
        if self.q.is_cuda:
            return _dequant_q8_bf16(self.q, self.d)
        return self.dequant_float().to(torch.bfloat16)

    def clear_transient_cache(self) -> None:
        self._cache_active = False
        self._w_bf16_cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _PrimeQ8STE.apply(x, self)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    @torch.no_grad()
    def commit_votes(
        self,
        threshold: int = 12,
        decay: float = 0.90,
        weight_decay: float = 0.02,
        max_stride: int = 1,
        error_feedback: bool = True,
        return_count: bool = False,
    ) -> int:
        n_elems = self.q.numel()
        if self.q.is_cuda:
            self.flips_step_tmp.zero_()
            self._cmt_step = (self._cmt_step + 1) & 0x7FFFFFFF
            grid = (triton.cdiv(n_elems, 512),)
            _q8_commit_votes_kernel[grid](
                self.q, self.vote_buf, self.flips_step_tmp,
                n_elems, int(threshold), int(max_stride),
                float(decay), float(weight_decay), self._cmt_step,
                DO_EF=bool(error_feedback), BLOCK=512,
            )
            n_flips_t = self.flips_step_tmp.sum(dtype=torch.int64)
            self.flips_total.add_(n_flips_t)
            return int(n_flips_t.item()) if return_count else 0

        v16 = self.vote_buf.to(torch.int16)
        abs_v = v16.abs()
        fired = abs_v >= int(threshold)
        sgn = torch.sign(v16)
        if max_stride > 1:
            stride = (abs_v // int(threshold)).clamp(1, int(max_stride))
            dq = torch.where(fired, sgn * stride, torch.zeros_like(v16))
        else:
            dq = torch.where(fired, sgn, torch.zeros_like(v16))
        q_new = (self.q.to(torch.int16) + dq).clamp(-127, 127).to(torch.int8)
        self.q.copy_(q_new)
        v_next = torch.where(fired, v16 - dq * int(threshold), v16) if error_feedback else torch.where(fired, torch.zeros_like(v16), v16)
        if weight_decay > 0.0:
            wd_f = -(q_new.float() / 127.0) * float(weight_decay)
            fl = torch.floor(wd_f)
            wd_i = (fl + (torch.rand_like(fl) < (wd_f - fl)).to(torch.float32)).to(torch.int16)
            v_next = (v_next + wd_i).clamp(-127, 127)
        if decay < 1.0:
            vf = v_next.float() * float(decay)
            fl = torch.floor(vf)
            v_next = (fl + (torch.rand_like(fl) < (vf - fl)).to(torch.float32)).to(torch.int16).clamp(-127, 127)
        self.vote_buf.copy_(v_next.to(torch.int8))
        n_flips = int(fired.sum().item())
        self.flips_total.add_(n_flips)
        return n_flips if return_count else 0

    @torch.no_grad()
    def rebalance_scales(
        self,
        rail_trigger: int = 122,
        grow_factor: float = 1.15,
        threshold: int = 12,
        error_feedback: bool = True,
        blk_chunk: int = 262144,
        max_d: float = 0.50,
    ) -> int:
        """Virtual-weight-invariant block-scale expansion preserving w_virt = (q + v/T) * d."""
        q_blk = self.q.view(-1, QK)
        d_flat = self.d.view(-1)
        v_blk = self.vote_buf.view(-1, QK)
        n_blk = q_blk.shape[0]
        cap_d = min(65000.0, float(max_d)) if (max_d is not None and max_d > 0.0) else 65000.0
        total_rebal = 0
        for b0 in range(0, n_blk, blk_chunk):
            b1 = min(n_blk, b0 + blk_chunk)
            qb_sub = q_blk[b0:b1]
            d_sub = d_flat[b0:b1]
            hit = qb_sub.abs().amax(dim=-1) >= rail_trigger
            if max_d is not None and max_d > 0.0:
                hit = hit & (d_sub.float() < float(max_d))
            idx_local = hit.nonzero(as_tuple=False).squeeze(-1)
            n_sub = int(idx_local.numel())
            if n_sub == 0:
                continue
            idx = idx_local + b0
            old_d = d_flat[idx].float()
            new_d = (old_d * grow_factor).clamp(max=cap_d).to(torch.float16)
            ratio = (old_d / new_d.float().clamp(min=1e-6)).unsqueeze(-1)
            q_exact = q_blk[idx].float() * ratio
            q_round = torch.round(q_exact).clamp(-127, 127)
            if error_feedback and threshold > 0:
                v_comp = (
                    torch.round((q_exact - q_round) * float(threshold) + v_blk[idx].float() * ratio)
                    .clamp(-127, 127)
                    .to(torch.int8)
                )
                v_blk[idx] = v_comp
            d_flat[idx] = new_d
            q_blk[idx] = q_round.to(torch.int8)
            total_rebal += n_sub
        return total_rebal

    def persistent_bytes(self) -> int:
        # 1B q (int8) + 1B vote_buf (int8) + 2B fp16 scale per 32 params = 2.0625 B/param
        n = self.q.numel()
        return n * 2 + (n // QK) * 2


def _set_child(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _block_index_of(name: str) -> Optional[int]:
    parts = name.split(".")
    if len(parts) >= 2 and parts[0] == "blocks" and parts[1].isdigit():
        return int(parts[1])
    return None


def convert_to_primal_q8(
    model: nn.Module,
    headroom: float = 1.05,
    cache_loop_dequant: bool = True,
    scale_aware_votes: bool = True,
    vote_clip: float = 16.0,
    exclude_names: Tuple[str, ...] = ("emb", "emb_up", "head_dn", "lm_head", "kan_bridge", "attn_res"),
) -> List[PrimeQ8Linear]:
    """Convert eligible body nn.Linear layers to shadowless V3_Q8_0 PrimeQ8Linear in-place."""
    cfg = getattr(model, "config", None)
    is_looped = bool(getattr(model, "is_looped", False))
    loop_start = int(getattr(cfg, "loop_start", 0)) if cfg is not None else 0
    loop_end = int(getattr(cfg, "loop_end", 0)) if cfg is not None else 0
    loop_passes = int(getattr(cfg, "loop_passes", 1)) if cfg is not None else 1

    targets: List[Tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(ex in name for ex in exclude_names):
            continue
        if mod.in_features % QK != 0:
            continue
        targets.append((name, mod))

    primal_layers: List[PrimeQ8Linear] = []
    for name, lin in targets:
        dev = lin.weight.device
        q8 = PrimeQ8Linear(
            in_features=lin.in_features,
            out_features=lin.out_features,
            bias=lin.bias is not None,
            vote_clip=vote_clip,
            scale_aware_votes=scale_aware_votes,
            cache_loop_dequant=cache_loop_dequant,
            headroom=headroom,
            init_weight=lin.weight.data,
        ).to(dev)
        if lin.bias is not None and q8.bias is not None:
            with torch.no_grad():
                q8.bias.copy_(lin.bias.data.float())
        blk_idx = _block_index_of(name)
        if is_looped and blk_idx is not None and loop_start <= blk_idx < loop_end:
            q8.is_loop_layer = True
            q8.loop_passes = max(1, loop_passes)
        _set_child(model, name, q8)
        primal_layers.append(q8)
    return primal_layers


@torch.no_grad()
def export_q8_bf16_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Materialize a V3_Q8_0 PRIMAL BioHybrid model into a strict-compatible BF16 state_dict."""
    out: Dict[str, torch.Tensor] = {}
    q8_prefixes: Dict[str, PrimeQ8Linear] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, PrimeQ8Linear):
            q8_prefixes[name] = mod

    skip_prefixes = tuple(f"{p}." for p in q8_prefixes)
    for k, v in model.state_dict().items():
        if any(k.startswith(sp) for sp in skip_prefixes):
            continue
        out[k] = v.detach().to(device="cpu", dtype=torch.bfloat16) if v.is_floating_point() else v.detach().cpu()

    for name, mod in q8_prefixes.items():
        out[f"{name}.weight"] = mod.dequant_bf16().detach().cpu()
        if mod.bias is not None:
            out[f"{name}.bias"] = mod.bias.detach().to(device="cpu", dtype=torch.bfloat16)
    return out


class PrimalQ8LoopOptimizer:
    """WSD vote-gate optimizer for shadowless V3_Q8_0 body + FP32 fused AdamW on aux params."""

    def __init__(
        self,
        model: nn.Module,
        primal_layers: List[PrimeQ8Linear],
        lr_max: float = 1.0e-3,
        lr_min: float = 1.0e-4,
        weight_decay: float = 0.05,
        vote_gain_start: float = 4.5,
        vote_gain_end: float = 0.8,
        threshold_start: int = 12,
        threshold_end: int = 18,
        decay_start: float = 0.90,
        decay_end: float = 0.96,
        discrete_wd: float = 0.02,
        max_stride: int = 1,
        vote_clip: float = 16.0,
        error_feedback: bool = True,
        warmup_steps: int = 1000,
        total_steps: int = 122070,
        cooldown_frac: float = 0.20,
        grad_accum: int = 1,
        loop_gain_exp: float = 1.0,
    ):
        self.model = model
        self.primal_layers = primal_layers
        self.lr_max = float(lr_max)
        self.lr_min = float(lr_min)
        self.vote_gain_start = float(vote_gain_start)
        self.vote_gain_end = float(vote_gain_end)
        self.threshold_start = int(threshold_start)
        self.threshold_end = int(threshold_end)
        self.decay_start = float(decay_start)
        self.decay_end = float(decay_end)
        self.discrete_wd = float(discrete_wd)
        self.max_stride = int(max_stride)
        self.vote_clip = float(vote_clip)
        self.error_feedback = bool(error_feedback)
        self.warmup_steps = max(1, int(warmup_steps))
        self.total_steps = max(1, int(total_steps))
        self.cooldown_frac = float(min(max(cooldown_frac, 0.0), 0.95))
        self.grad_accum = max(1, int(grad_accum))
        self.loop_gain_exp = float(loop_gain_exp)
        self.step_count = 0
        self.total_discrete_elems = sum(m.q.numel() for m in primal_layers)

        decay_p, nodecay_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in n or "logit" in n or "bias" in n or "alpha" in n or "gate" in n:
                nodecay_p.append(p)
            else:
                decay_p.append(p)
        use_fused = torch.cuda.is_available()
        self.aux_opt = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": weight_decay},
                {"params": nodecay_p, "weight_decay": 0.0},
            ],
            lr=lr_max,
            betas=(0.9, 0.95),
            fused=use_fused,
        )
        self._apply_schedule(0)

    def _schedule_full(self, step: int) -> Tuple[float, float, int, float]:
        if step < self.warmup_steps:
            frac = float(step + 1) / float(self.warmup_steps)
            return (
                self.lr_max * frac,
                self.vote_gain_start * (0.25 + 0.75 * frac),
                self.threshold_start,
                self.decay_start,
            )
        cooldown_steps = max(1, int(round(self.total_steps * self.cooldown_frac)))
        decay_start_step = max(self.warmup_steps, self.total_steps - cooldown_steps)
        if step < decay_start_step:
            return self.lr_max, self.vote_gain_start, self.threshold_start, self.decay_start
        prog = min(1.0, float(step - decay_start_step) / float(max(1, self.total_steps - decay_start_step)))
        c = 0.5 * (1.0 + math.cos(math.pi * prog))
        lr = self.lr_min + (self.lr_max - self.lr_min) * c
        gain = self.vote_gain_end + (self.vote_gain_start - self.vote_gain_end) * c
        th = int(round(self.threshold_end - (self.threshold_end - self.threshold_start) * c))
        dec = self.decay_end - (self.decay_end - self.decay_start) * c
        return lr, gain, max(1, th), dec

    def _schedule(self, step: int) -> Tuple[float, float]:
        lr, gain, _, _ = self._schedule_full(step)
        return lr, gain

    def _apply_schedule(self, step: int) -> Tuple[float, float, int, float]:
        lr, gain, th, dec = self._schedule_full(step)
        for pg in self.aux_opt.param_groups:
            pg["lr"] = lr
        for m in self.primal_layers:
            m.vote_gain = gain / float(self.grad_accum * (float(m.loop_passes) ** self.loop_gain_exp))
            m.vote_clip = self.vote_clip
        return lr, gain, th, dec

    def zero_grad(self) -> None:
        self.aux_opt.zero_grad(set_to_none=True)

    def step(self, return_flip_pct: bool = False) -> Dict[str, float]:
        lr, gain, th, dec = self._apply_schedule(self.step_count)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.aux_opt.step()

        total_flips = 0
        for m in self.primal_layers:
            total_flips += m.commit_votes(
                threshold=th,
                decay=dec,
                weight_decay=self.discrete_wd,
                max_stride=self.max_stride,
                error_feedback=self.error_feedback,
                return_count=return_flip_pct,
            )
        self.step_count += 1
        self._apply_schedule(self.step_count)
        out = {"lr": lr, "vote_gain": gain, "threshold": th, "decay": dec}
        if return_flip_pct and self.total_discrete_elems > 0:
            out["flip_pct"] = 100.0 * float(total_flips) / float(self.total_discrete_elems)
        return out

    @torch.no_grad()
    def rebalance_scales(self, rail_trigger: int = 122, grow_factor: float = 1.15, max_d: float = 0.50) -> int:
        _, _, th, _ = self._schedule_full(self.step_count)
        return sum(
            m.rebalance_scales(
                rail_trigger=rail_trigger,
                grow_factor=grow_factor,
                threshold=th,
                error_feedback=self.error_feedback,
                max_d=max_d,
            )
            for m in self.primal_layers
        )

    def memory_report(self) -> Dict[str, float]:
        primal_b = sum(m.persistent_bytes() for m in self.primal_layers)
        aux_p = sum(p.numel() for pg in self.aux_opt.param_groups for p in pg["params"])
        aux_b = aux_p * 12  # FP32 master + AdamW m/v
        return {
            "primal_params_m": self.total_discrete_elems / 1e6,
            "primal_state_mb": primal_b / (1024 ** 2),
            "aux_params_m": aux_p / 1e6,
            "aux_est_mb": aux_b / (1024 ** 2),
            "total_est_mb": (primal_b + aux_b) / (1024 ** 2),
            "bytes_per_primal_param": primal_b / max(1, self.total_discrete_elems),
        }
