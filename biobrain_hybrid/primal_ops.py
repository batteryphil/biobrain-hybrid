"""Speed-optimized shadowless 3-bit (P3_G32) Error-Feedback PRIMAL ops for BioBrain-Hybrid Loop-300M.

Optimizations over the v1 prototype:
  - ``single_pass_vote=True``: fuses grad_d, u_rms update, and stochastic vote accumulation
    into ONE Triton kernel launch per backward (uses lagged u_rms_ema after step 0).
  - ``cache_loop_dequant=True``: caches dequantized BF16/FP8 weights on looped-core layers
    across all 3 passes of a microbatch, cutting dequant launches by 2/3.
  - ``defer_vote_accum=True``: optional transient grad_w accumulator for looped-core layers
    so Kronecker vote preconditioning runs ONCE per microbatch instead of 3x.
  - Zero GPU->CPU sync stalls in backward: replaces blocking ``if not finite_d.all():``
    with branchless ``torch.nan_to_num``.
  - Tunable Triton launch sizes (``DEQUANT_BLOCK_B``, ``VOTE_BLOCK_N``) and RDNA4 FP8
    ``torch._scaled_mm`` paths (``fp8_scope='none'|'ffn'|'all'``).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

# Signed symmetric prime-harmonic 3-bit grid (SQNR = 15.43 dB on Gaussian weights).
P3_LUT_INT = [-107, -67, -37, -13, 13, 37, 67, 107]
P3_LUT_LIST = [v / 107.0 for v in P3_LUT_INT]
P3_MIDS_LIST = [0.5 * (P3_LUT_LIST[i] + P3_LUT_LIST[i + 1]) for i in range(len(P3_LUT_LIST) - 1)]
P3_STEP_LIST = [
    P3_LUT_LIST[1] - P3_LUT_LIST[0],
    *[
        0.5 * min(P3_LUT_LIST[i] - P3_LUT_LIST[i - 1], P3_LUT_LIST[i + 1] - P3_LUT_LIST[i])
        + 0.25 * (P3_LUT_LIST[i + 1] - P3_LUT_LIST[i - 1])
        for i in range(1, len(P3_LUT_LIST) - 1)
    ],
    P3_LUT_LIST[-1] - P3_LUT_LIST[-2],
]
_P3_STEP_MEAN = sum(P3_STEP_LIST) / len(P3_STEP_LIST)

# Runtime tunable launch params (adjusted by sweep scripts without recompiling unrelated code)
DEQUANT_BLOCK_B = 128
DEQUANT_NUM_WARPS = 4
VOTE_BLOCK_N = 64
VOTE_NUM_WARPS = 8
EMA_STRIDE = 16


@triton.jit
def _dequant_p3_g32_kernel(
    q_ptr,
    d_ptr,
    lut_ptr,
    inv_s_ptr,
    out_ptr,
    n_blocks,
    TO_FP8: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    b_offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask_b = b_offs < n_blocks
    d = tl.load(d_ptr + b_offs, mask=mask_b, other=0.0).to(tl.float32)
    elem_offs = b_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
    qi = tl.load(q_ptr + elem_offs, mask=mask_b[:, None], other=0).to(tl.int32)
    lv = tl.load(lut_ptr + qi)
    w = lv * d[:, None]
    if TO_FP8:
        inv_s = tl.load(inv_s_ptr)
        w = tl.clamp(w * inv_s, -448.0, 448.0).to(out_ptr.dtype.element_ty)
    else:
        w = w.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + elem_offs, w, mask=mask_b[:, None])


@triton.jit
def _dequant_p3_g32_fp8_col_kernel(
    q_ptr,
    d_ptr,
    lut_ptr,
    inv_s_ptr,
    out_col_ptr,
    N,
    K_blocks,
    BLOCK_N: tl.constexpr,
):
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    n_offs = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = pk * 32 + tl.arange(0, 32)
    mask_n = n_offs < N
    d = tl.load(d_ptr + n_offs * K_blocks + pk, mask=mask_n, other=0.0).to(tl.float32)
    inv_s = tl.load(inv_s_ptr)
    qi = tl.load(
        q_ptr + n_offs[:, None] * (K_blocks * 32) + k_offs[None, :],
        mask=mask_n[:, None],
        other=0,
    ).to(tl.int32)
    lv = tl.load(lut_ptr + qi)
    w = tl.clamp(lv * d[:, None] * inv_s, -448.0, 448.0).to(out_col_ptr.dtype.element_ty)
    tl.store(out_col_ptr + k_offs[:, None] * N + n_offs[None, :], tl.trans(w), mask=mask_n[None, :])


@triton.jit
def _quant_fp8_row_col_kernel(
    src_ptr,
    out_r_ptr,
    out_t_ptr,
    M,
    D,
    inv_s_ptr,
    WRITE_T: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    pm = tl.program_id(0)
    pd = tl.program_id(1)
    m_offs = pm * BM + tl.arange(0, BM)
    d_offs = pd * BD + tl.arange(0, BD)
    mask = (m_offs[:, None] < M) & (d_offs[None, :] < D)
    inv_s = tl.load(inv_s_ptr)
    x = tl.load(src_ptr + m_offs[:, None] * D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    x8 = tl.clamp(x * inv_s, -448.0, 448.0).to(out_r_ptr.dtype.element_ty)
    tl.store(out_r_ptr + m_offs[:, None] * D + d_offs[None, :], x8, mask=mask)
    if WRITE_T:
        mask_t = (d_offs[:, None] < D) & (m_offs[None, :] < M)
        tl.store(out_t_ptr + d_offs[:, None] * M + m_offs[None, :], tl.trans(x8), mask=mask_t)


@triton.jit
def _primal_vote_accumulate_p3_kernel(
    gw_ptr,
    q_ptr,
    d_ptr,
    lut_ptr,
    step_lut_ptr,
    h_tilde_ptr,
    g_tilde_ptr,
    grad_d_ptr,
    vb_ptr,
    u_sq_ptr,
    inv_step_mean_ptr,
    vote_scale_ptr,
    vote_clip,
    seed,
    N,
    K_blk,
    DO_GRAD_D_AND_RMS: tl.constexpr,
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
    qi = tl.load(q_ptr + offs, mask=mask_n[:, None], other=0).to(tl.int32)
    if DO_GRAD_D_AND_RMS:
        lv = tl.load(lut_ptr + qi)
        gd = tl.sum(gw * lv, axis=1)
        gd = tl.where((gd == gd) & (tl.abs(gd) < 1e12), gd, 0.0)
        tl.store(grad_d_ptr + n_offs * K_blk + pk, gd, mask=mask_n)

    d_val = tl.load(d_ptr + n_offs * K_blk + pk, mask=mask_n, other=0.0).to(tl.float32)
    d_sgn = tl.where(d_val < 0.0, -1.0, tl.where(d_val > 0.0, 1.0, 0.0))
    sv = tl.load(step_lut_ptr + qi)
    inv_sm = tl.load(inv_step_mean_ptr)
    sw_tilde = tl.abs(d_val[:, None]) * sv * inv_sm + 0.05

    gt = tl.load(g_tilde_ptr + n_offs, mask=mask_n, other=1.0)
    ht = tl.load(h_tilde_ptr + k_offs)
    u_un = -(d_sgn[:, None] * gw) / (sw_tilde * gt[:, None] * ht[None, :])
    finite = (u_un == u_un) & (tl.abs(u_un) < 1e12)
    u_un = tl.where(finite & mask_n[:, None], u_un, 0.0)

    if DO_GRAD_D_AND_RMS:
        u_sq = tl.sum(u_un * u_un)
        tl.atomic_add(u_sq_ptr + ((pn + pk) & 63), u_sq)

    if DO_VOTE:
        v_scale = tl.load(vote_scale_ptr)
        raw_v = tl.clamp(u_un * v_scale, -vote_clip, vote_clip)
        u_rand = tl.rand(seed, offs.to(tl.uint32))
        vi = tl.floor(raw_v + u_rand).to(tl.int32)
        vb_old = tl.load(vb_ptr + offs, mask=mask_n[:, None], other=0).to(tl.int32)
        vb_new = tl.maximum(tl.minimum(vb_old + vi, 127), -127).to(tl.int8)
        tl.store(vb_ptr + offs, vb_new, mask=mask_n[:, None])


@triton.jit
def _count_cand_p3_kernel(
    q_ptr, vb_ptr, cand_slots_ptr, n_elems, th, max_idx, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    v = tl.load(vb_ptr + offs, mask=mask, other=0).to(tl.int32)
    q = tl.load(q_ptr + offs, mask=mask, other=0).to(tl.int32)
    cand = (((v >= th) & (q < max_idx)) | ((v <= -th) & (q > 0))) & mask
    cnt = tl.sum(cand.to(tl.int32))
    if cnt > 0:
        tl.atomic_add(cand_slots_ptr + (pid & 63), cnt)


@triton.jit
def _commit_votes_p3_kernel(
    q_ptr,
    vb_ptr,
    cand_slots_ptr,
    flip_slots_ptr,
    n_elems,
    th,
    max_idx,
    max_flips_f,
    seed,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    v = tl.load(vb_ptr + offs, mask=mask, other=0).to(tl.int32)
    q = tl.load(q_ptr + offs, mask=mask, other=0).to(tl.int32)

    cand = (((v >= th) & (q < max_idx)) | ((v <= -th) & (q > 0))) & mask
    nc = tl.sum(tl.load(cand_slots_ptr + tl.arange(0, 64))).to(tl.float32)
    keep_prob = tl.minimum(1.0, max_flips_f / tl.maximum(1.0, nc))
    u_rand = tl.rand(seed, offs.to(tl.uint32))
    flip = cand & (u_rand < keep_prob)

    delta = tl.where(flip, tl.where(v > 0, 1, -1), 0)
    q_new = tl.maximum(tl.minimum(q + delta, max_idx), 0)
    v_new = tl.where(flip, v - delta * th, v)
    at_rail = ((q_new == max_idx) & (v_new > 0)) | ((q_new == 0) & (v_new < 0))
    v_new = tl.where(at_rail, v_new // 2, v_new)
    v_new = tl.maximum(tl.minimum(v_new, 127), -127)

    tl.store(q_ptr + offs, q_new.to(tl.int8), mask=mask)
    tl.store(vb_ptr + offs, v_new.to(tl.int8), mask=mask)
    n_flips = tl.sum(flip.to(tl.int32))
    if n_flips > 0:
        tl.atomic_add(flip_slots_ptr + (pid & 63), n_flips)


def dequant_p3_bf16(q_idx: torch.Tensor, d_eff: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    out_f, in_f = q_idx.shape
    n_blocks = (out_f * in_f) // 32
    w = torch.empty((out_f, in_f), device=q_idx.device, dtype=torch.bfloat16)
    d_use = d_eff.detach()
    if d_use.dtype == torch.float32:
        d_use = d_use.half()
    if not d_use.is_contiguous():
        d_use = d_use.contiguous()
    _dequant_p3_g32_kernel[(triton.cdiv(n_blocks, DEQUANT_BLOCK_B),)](
        q_idx, d_use, lut, d_use, w, n_blocks,
        TO_FP8=False, BLOCK_B=DEQUANT_BLOCK_B, num_warps=DEQUANT_NUM_WARPS,
    )
    return w


def dequant_p3_fp8(
    q_idx: torch.Tensor, d_eff: torch.Tensor, lut: torch.Tensor, col_major_t: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    out_f, in_f = q_idx.shape
    d_use = d_eff.detach()
    if not d_use.is_contiguous():
        d_use = d_use.contiguous()
    amax = d_use.abs().amax().float().clamp(min=1e-12)
    s_w = amax / 448.0
    inv_s_w = 448.0 / amax
    if d_use.dtype == torch.float32:
        d_use = d_use.half()
    if col_major_t:
        w8_t = torch.empty((in_f, out_f), device=q_idx.device, dtype=torch.float8_e4m3fn)
        _dequant_p3_g32_fp8_col_kernel[(triton.cdiv(out_f, 32), in_f // 32)](
            q_idx, d_use, lut, inv_s_w, w8_t, out_f, in_f // 32, BLOCK_N=32, num_warps=4,
        )
        return w8_t.t(), s_w
    w8 = torch.empty((out_f, in_f), device=q_idx.device, dtype=torch.float8_e4m3fn)
    n_blocks = (out_f * in_f) // 32
    _dequant_p3_g32_kernel[(triton.cdiv(n_blocks, DEQUANT_BLOCK_B),)](
        q_idx, d_use, lut, inv_s_w, w8, n_blocks,
        TO_FP8=True, BLOCK_B=DEQUANT_BLOCK_B, num_warps=DEQUANT_NUM_WARPS,
    )
    return w8, s_w


def quant_fp8_act(
    x2d: torch.Tensor, write_t: bool = True
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    M, D = x2d.shape
    xc = x2d if x2d.is_contiguous() else x2d.contiguous()
    amax = xc.abs().amax().float().clamp(min=1e-12)
    s = amax / 448.0
    inv_s = 448.0 / amax
    x8 = torch.empty((M, D), device=x2d.device, dtype=torch.float8_e4m3fn)
    x8_t = torch.empty((D, M), device=x2d.device, dtype=torch.float8_e4m3fn) if write_t else x8
    _quant_fp8_row_col_kernel[(triton.cdiv(M, 32), triton.cdiv(D, 32))](
        xc, x8, x8_t, M, D, inv_s, WRITE_T=write_t, BM=32, BD=32, num_warps=4,
    )
    return x8, (x8_t if write_t else None), s


def _apply_vote_and_grad_d(
    mod: "PrimeP3Linear",
    grad_w: torch.Tensor,
    q_idx: torch.Tensor,
    d_det: torch.Tensor,
    h_cur: torch.Tensor,
    g_cur: torch.Tensor,
) -> torch.Tensor:
    out_f, in_f = mod.out_features, mod.in_features
    n_grp = in_f // 32
    grad_d = torch.empty((out_f, n_grp), device=q_idx.device, dtype=torch.float32)

    with torch.no_grad():
        if not mod.ema_initialized:
            mod.h_in_ema.copy_(h_cur)
            mod.g_out_ema.copy_(g_cur)
            mod.ema_initialized = True
        else:
            mod.h_in_ema.mul_(0.95).add_(h_cur, alpha=0.05)
            mod.g_out_ema.mul_(0.95).add_(g_cur, alpha=0.05)

        h_tilde = (mod.h_in_ema / mod.h_in_ema.mean().clamp(min=1e-20)).sqrt() + 0.05
        g_tilde = (mod.g_out_ema / mod.g_out_ema.mean().clamp(min=1e-30)).sqrt() + 0.05
        inv_step_mean = (d_det.abs().mean() * _P3_STEP_MEAN).clamp(min=1e-8).reciprocal()

        mod.u_sq_accum.zero_()
        mod._rng_step = (mod._rng_step + 1) & 0x7FFFFFFF
        grid = (triton.cdiv(out_f, VOTE_BLOCK_N), n_grp)

        use_single = mod.single_pass_vote and mod.u_rms_initialized and mod.vote_gain > 0.0
        if use_single:
            vote_scale = mod.vote_gain / mod.u_rms_ema.clamp(min=1e-12)
            _primal_vote_accumulate_p3_kernel[grid](
                grad_w, q_idx, d_det, mod.lut, mod.step_lut,
                h_tilde, g_tilde, grad_d, mod.vote_buf, mod.u_sq_accum,
                inv_step_mean, vote_scale, mod.vote_clip, mod._rng_step,
                out_f, n_grp, DO_GRAD_D_AND_RMS=True, DO_VOTE=True,
                BLOCK_N=VOTE_BLOCK_N, num_warps=VOTE_NUM_WARPS,
            )
            u_rms_cur = (mod.u_sq_accum.sum() * (1.0 / float(out_f * in_f))).sqrt().clamp(min=1e-12)
            mod.u_rms_ema.mul_(0.85).add_(u_rms_cur, alpha=0.15)
        else:
            _primal_vote_accumulate_p3_kernel[grid](
                grad_w, q_idx, d_det, mod.lut, mod.step_lut,
                h_tilde, g_tilde, grad_d, mod.vote_buf, mod.u_sq_accum,
                inv_step_mean, mod.u_sq_accum, mod.vote_clip, mod._rng_step,
                out_f, n_grp, DO_GRAD_D_AND_RMS=True, DO_VOTE=False,
                BLOCK_N=VOTE_BLOCK_N, num_warps=VOTE_NUM_WARPS,
            )
            u_rms_cur = (mod.u_sq_accum.sum() * (1.0 / float(out_f * in_f))).sqrt().clamp(min=1e-12)
            if not mod.u_rms_initialized:
                mod.u_rms_ema.copy_(u_rms_cur)
                mod.u_rms_initialized = True
            else:
                mod.u_rms_ema.mul_(0.85).add_(u_rms_cur, alpha=0.15)

            if mod.vote_gain > 0.0:
                vote_scale = mod.vote_gain / u_rms_cur
                _primal_vote_accumulate_p3_kernel[grid](
                    grad_w, q_idx, d_det, mod.lut, mod.step_lut,
                    h_tilde, g_tilde, grad_d, mod.vote_buf, mod.u_sq_accum,
                    inv_step_mean, vote_scale, mod.vote_clip, mod._rng_step + 7,
                    out_f, n_grp, DO_GRAD_D_AND_RMS=False, DO_VOTE=True,
                    BLOCK_N=VOTE_BLOCK_N, num_warps=VOTE_NUM_WARPS,
                )
    return grad_d


class _PrimeP3STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, q_idx: torch.Tensor, d_eff: torch.Tensor, mod: "PrimeP3Linear"):
        orig_shape = x.shape
        x_2d = x.reshape(-1, mod.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_bf16 = x_2d.to(torch.bfloat16)
        else:
            x_bf16 = x_2d
        if mod.exec_mode == "fp8":
            need_t = any(ctx.needs_input_grad)
            x8, x8_t, sx = quant_fp8_act(x_bf16, write_t=need_t)
            if mod._cache_active and mod._w_fp8_cache is not None:
                w8, sw = mod._w_fp8_cache
            else:
                w8, sw = dequant_p3_fp8(q_idx, d_eff, mod.lut, col_major_t=False)
                if mod._cache_active:
                    mod._w_fp8_cache = (w8, sw)
            y = torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
            ctx.save_for_backward(x_bf16, x8_t if need_t else x8, sx, q_idx, d_eff)
        else:
            if mod._cache_active and mod._w_bf16_cache is not None:
                w = mod._w_bf16_cache
            else:
                w = dequant_p3_bf16(q_idx, d_eff, mod.lut)
                if mod._cache_active:
                    mod._w_bf16_cache = w
            y = torch.matmul(x_bf16, w.t())
            ctx.save_for_backward(x_bf16, q_idx, d_eff)
        ctx.orig_shape = orig_shape
        ctx.mod = mod
        return y.reshape(*orig_shape[:-1], mod.out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        mod: PrimeP3Linear = ctx.mod
        out_f = mod.out_features
        go_2d = grad_out.reshape(-1, out_f)
        if go_2d.dtype != torch.bfloat16:
            go_2d = go_2d.to(torch.bfloat16)

        if mod.exec_mode == "fp8":
            x_bf16, x8_t, sx, q_idx, d_eff = ctx.saved_tensors
            go8, go8_t, sg = quant_fp8_act(go_2d, write_t=True)
            if mod._cache_active and mod._w_fp8_col_cache is not None:
                w8_col, sw = mod._w_fp8_col_cache
            else:
                w8_col, sw = dequant_p3_fp8(q_idx, d_eff, mod.lut, col_major_t=True)
                if mod._cache_active:
                    mod._w_fp8_col_cache = (w8_col, sw)
            grad_x = torch._scaled_mm(go8, w8_col, scale_a=sg, scale_b=sw, out_dtype=torch.bfloat16)
            grad_w = torch._scaled_mm(go8_t, x8_t.t(), scale_a=sg, scale_b=sx, out_dtype=torch.bfloat16)
            del go8, go8_t
        else:
            x_bf16, q_idx, d_eff = ctx.saved_tensors
            if mod._cache_active and mod._w_bf16_cache is not None:
                w = mod._w_bf16_cache
            else:
                w = dequant_p3_bf16(q_idx, d_eff, mod.lut)
            grad_x = torch.matmul(go_2d, w)
            grad_w = torch.matmul(go_2d.t(), x_bf16)

        grad_x = grad_x.reshape(ctx.orig_shape)
        s = EMA_STRIDE
        if s > 1 and x_bf16.size(0) >= s * 16:
            h_cur = x_bf16[::s].float().square_().mean(dim=0)
            g_cur = go_2d[::s].float().square_().mean(dim=0)
        else:
            h_cur = x_bf16.float().square_().mean(dim=0)
            g_cur = go_2d.float().square_().mean(dim=0)

        if mod.defer_vote_accum and mod._defer_active:
            with torch.no_grad():
                if mod._gw_accum is None:
                    mod._gw_accum = grad_w.clone()
                    mod._h_accum = h_cur
                    mod._g_accum = g_cur
                    mod._accum_count = 1
                else:
                    mod._gw_accum.add_(grad_w)
                    mod._h_accum.add_(h_cur)
                    mod._g_accum.add_(g_cur)
                    mod._accum_count += 1
            # Return exact zero grad_d on intermediate deferred passes; flushed once in flush_deferred_votes()
            return grad_x, None, torch.zeros_like(d_eff), None

        grad_d = _apply_vote_and_grad_d(mod, grad_w, q_idx, d_eff.detach(), h_cur, g_cur)
        del grad_w
        return grad_x, None, grad_d, None


class PrimeP3Linear(nn.Module):
    """Shadowless 3-bit (P3_G32) Error-Feedback PRIMAL Linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        exec_mode: str = "bf16",
        vote_gain: float = 2.5,
        vote_clip: float = 24.0,
        single_pass_vote: bool = True,
        cache_loop_dequant: bool = True,
        defer_vote_accum: bool = False,
        init_weight: Optional[torch.Tensor] = None,
        init_std: float = 0.02,
    ):
        super().__init__()
        assert in_features % 32 == 0, f"in_features ({in_features}) must be divisible by 32"
        assert exec_mode in ("fp8", "bf16")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = 32
        self.max_idx = len(P3_LUT_LIST) - 1
        self.exec_mode = exec_mode
        self.vote_gain = float(vote_gain)
        self.vote_clip = float(vote_clip)
        self.single_pass_vote = bool(single_pass_vote)
        self.cache_loop_dequant = bool(cache_loop_dequant)
        self.defer_vote_accum = bool(defer_vote_accum)

        lut_t = torch.tensor(P3_LUT_LIST, dtype=torch.float32)
        mids_t = torch.tensor(P3_MIDS_LIST, dtype=torch.float32)
        with torch.no_grad():
            if init_weight is None:
                w = torch.empty((out_features, in_features), dtype=torch.float32)
                nn.init.normal_(w, mean=0.0, std=init_std)
            else:
                w = init_weight.detach().float().cpu()
            wb = w.view(out_features, in_features // 32, 32)
            d_f = (wb.abs().amax(dim=-1) * 0.90).clamp(min=1e-6).to(torch.float16).float()
            q_init = torch.searchsorted(mids_t, wb / d_f.unsqueeze(-1)).view(out_features, in_features)

        self.register_buffer("q_idx", q_init.to(torch.int8).contiguous())
        self.register_buffer("vote_buf", torch.zeros_like(self.q_idx, dtype=torch.int8))
        self.register_buffer("lut", lut_t)
        self.register_buffer("step_lut", torch.tensor(P3_STEP_LIST, dtype=torch.float32))
        self.register_buffer("h_in_ema", torch.zeros(in_features, dtype=torch.float32))
        self.register_buffer("g_out_ema", torch.zeros(out_features, dtype=torch.float32))
        self.register_buffer("u_rms_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("u_sq_accum", torch.zeros(64, dtype=torch.float32))
        self.register_buffer("cand_cnt_tmp", torch.zeros(64, dtype=torch.int32))
        self.register_buffer("flips_step_tmp", torch.zeros(64, dtype=torch.int32))
        self.register_buffer("flips_total", torch.zeros((), dtype=torch.int64))

        self.register_buffer("d_scale_unit", d_f.contiguous())
        self.d_mul = nn.Parameter(torch.ones_like(d_f, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        self.ema_initialized = False
        self.u_rms_initialized = False
        self._rng_step = 17
        self._cmt_step = 101

        # Transient per-step caches (never saved in state_dict)
        self._cache_active = False
        self._w_bf16_cache: Optional[torch.Tensor] = None
        self._w_fp8_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._w_fp8_col_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        self._defer_active = False
        self._gw_accum: Optional[torch.Tensor] = None
        self._h_accum: Optional[torch.Tensor] = None
        self._g_accum: Optional[torch.Tensor] = None
        self._accum_count = 0

    def cur_d(self) -> torch.Tensor:
        d_cont = self.d_scale_unit * self.d_mul
        d_f16 = d_cont.detach().to(torch.float16).to(d_cont.dtype)
        return d_cont + (d_f16 - d_cont).detach()

    def clear_transient_cache(self) -> None:
        self._cache_active = False
        self._w_bf16_cache = None
        self._w_fp8_cache = None
        self._w_fp8_col_cache = None

    def flush_deferred_votes(self) -> None:
        if self._gw_accum is None or self._accum_count == 0:
            self._defer_active = False
            return
        inv_c = 1.0 / float(self._accum_count)
        d_det = (self.d_scale_unit * self.d_mul.detach()).to(torch.float32)
        grad_d = _apply_vote_and_grad_d(
            self,
            self._gw_accum,
            self.q_idx,
            d_det,
            self._h_accum * inv_c,
            self._g_accum * inv_c,
        )
        # Scale grad_d back to match d_mul chain rule (d_eff = d_scale_unit * d_mul)
        g_dm = grad_d * self.d_scale_unit
        if self.d_mul.grad is None:
            self.d_mul.grad = g_dm
        else:
            self.d_mul.grad.add_(g_dm)
        self._gw_accum = None
        self._h_accum = None
        self._g_accum = None
        self._accum_count = 0
        self._defer_active = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _PrimeP3STE.apply(x, self.q_idx, self.cur_d(), self)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    @torch.no_grad()
    def commit_votes(self, threshold: int = 12, max_frac: float = 0.04, return_count: bool = False) -> int:
        n_elems = self.q_idx.numel()
        max_flips_f = float(max(1, int(n_elems * max_frac)))
        self.cand_cnt_tmp.zero_()
        self.flips_step_tmp.zero_()
        self._cmt_step = (self._cmt_step + 1) & 0x7FFFFFFF
        grid = (triton.cdiv(n_elems, 512),)
        _count_cand_p3_kernel[grid](
            self.q_idx, self.vote_buf, self.cand_cnt_tmp, n_elems, int(threshold), self.max_idx, BLOCK=512
        )
        _commit_votes_p3_kernel[grid](
            self.q_idx, self.vote_buf, self.cand_cnt_tmp, self.flips_step_tmp,
            n_elems, int(threshold), self.max_idx, max_flips_f, self._cmt_step, BLOCK=512,
        )
        n_flips_t = self.flips_step_tmp.sum(dtype=torch.int64)
        self.flips_total.add_(n_flips_t)
        return int(n_flips_t.item()) if return_count else 0

    @torch.no_grad()
    def rebalance_rails(self, rail_frac_thresh: float = 0.75, scale_factor: float = 1.30) -> int:
        rebal = 0
        dm = self.d_mul.data
        drifted = (dm.abs() > 4.0) | ((dm.abs() < 0.25) & (dm.abs() > 1e-4))
        if drifted.any():
            factor = dm.abs().clamp(min=1e-4)
            new_unit = (self.d_scale_unit * factor).clamp(min=1e-6)
            self.d_scale_unit.copy_(torch.where(drifted, new_unit, self.d_scale_unit))
            self.d_mul.data.copy_(torch.where(drifted, torch.where(dm < 0, -1.0, 1.0), dm))
            rebal += int(drifted.sum().item())

        qg = self.q_idx.view(self.out_features, self.in_features // 32, 32)
        sat = ((qg == 0) | (qg == self.max_idx)).float().mean(dim=-1) >= rail_frac_thresh
        if sat.any():
            d_cur = (self.d_scale_unit * self.d_mul.data).float()
            w_cur = self.lut[qg.long()] * d_cur.unsqueeze(-1)
            d_new = (d_cur * scale_factor).clamp(min=1e-6)
            mids = torch.tensor(P3_MIDS_LIST, device=qg.device, dtype=torch.float32)
            q_new = torch.searchsorted(mids, w_cur / d_new.unsqueeze(-1)).to(torch.int8)
            self.q_idx.copy_(torch.where(sat.unsqueeze(-1), q_new, qg).view_as(self.q_idx))
            vb_g = self.vote_buf.view_as(qg)
            vb_half = torch.trunc(vb_g.float() * 0.5).to(torch.int8)
            self.vote_buf.copy_(torch.where(sat.unsqueeze(-1), vb_half, vb_g).view_as(self.vote_buf))
            self.d_scale_unit.copy_(torch.where(sat, self.d_scale_unit * scale_factor, self.d_scale_unit))
            rebal += int(sat.sum().item())
        return rebal

    def persistent_bytes(self) -> int:
        # 1B q_idx + 1B vote_buf + 2B fp16 unit scale + 4B fp32 d_mul (per 32 params)
        n = self.q_idx.numel()
        n_g = n // 32
        return n * 2 + n_g * 6


@torch.no_grad()
def export_bf16_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Materialize a PRIMAL-converted BioHybrid model into a strict-compatible BF16 state_dict."""
    out: Dict[str, torch.Tensor] = {}
    primal_prefixes: Dict[str, PrimeP3Linear] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, PrimeP3Linear):
            primal_prefixes[name] = mod

    skip_prefixes = tuple(f"{p}." for p in primal_prefixes)
    for k, v in model.state_dict().items():
        if any(k.startswith(sp) for sp in skip_prefixes):
            continue
        out[k] = v.detach().to(device="cpu", dtype=torch.bfloat16) if v.is_floating_point() else v.detach().cpu()

    for name, mod in primal_prefixes.items():
        d_eff = (mod.d_scale_unit * mod.d_mul.detach()).to(torch.float32)
        if mod.q_idx.is_cuda:
            w = dequant_p3_bf16(mod.q_idx, d_eff, mod.lut).detach().cpu()
        else:
            qg = mod.q_idx.view(mod.out_features, mod.in_features // 32, 32).long()
            w = (mod.lut[qg] * d_eff.unsqueeze(-1)).reshape(mod.out_features, mod.in_features).to(torch.bfloat16).cpu()
        out[f"{name}.weight"] = w
        if mod.bias is not None:
            out[f"{name}.bias"] = mod.bias.detach().to(device="cpu", dtype=torch.bfloat16)
    return out


def _set_child(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def convert_to_primal_p3(
    model: nn.Module,
    fp8_scope: str = "none",
    single_pass_vote: bool = True,
    cache_loop_dequant: bool = True,
    defer_vote_accum: bool = False,
    vote_gain: float = 2.5,
    vote_clip: float = 24.0,
    exclude_names: Tuple[str, ...] = ("emb", "emb_up", "head_dn", "lm_head", "kan_bridge", "attn_res"),
) -> List[PrimeP3Linear]:
    """Convert eligible body nn.Linear layers to shadowless PrimeP3Linear in-place."""
    assert fp8_scope in ("none", "ffn", "all")
    targets: List[Tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(ex in name for ex in exclude_names):
            continue
        if mod.in_features % 32 != 0:
            continue
        if fp8_scope != "none" and (mod.in_features % 16 != 0 or mod.out_features % 16 != 0):
            continue
        targets.append((name, mod))

    primal_layers: List[PrimeP3Linear] = []
    for name, lin in targets:
        is_ffn = ".mlp." in name or "w_gate" in name or "w_up" in name or "w_down" in name
        exec_mode = "fp8" if (fp8_scope == "all" or (fp8_scope == "ffn" and is_ffn)) else "bf16"
        dev = lin.weight.device
        p3 = PrimeP3Linear(
            in_features=lin.in_features,
            out_features=lin.out_features,
            bias=lin.bias is not None,
            exec_mode=exec_mode,
            vote_gain=vote_gain,
            vote_clip=vote_clip,
            single_pass_vote=single_pass_vote,
            cache_loop_dequant=cache_loop_dequant,
            defer_vote_accum=defer_vote_accum,
            init_weight=lin.weight.data,
        ).to(dev)
        if lin.bias is not None:
            with torch.no_grad():
                p3.bias.copy_(lin.bias.data.float())
        _set_child(model, name, p3)
        primal_layers.append(p3)
    return primal_layers


@contextmanager
def primal_step_context(
    primal_layers: Iterable[PrimeP3Linear],
    cache_dequant: bool = True,
    defer_votes: bool = False,
):
    """Enable per-step dequant weight caching and optional deferred vote accumulation."""
    layers = list(primal_layers)
    try:
        for m in layers:
            m._cache_active = bool(cache_dequant and m.cache_loop_dequant)
            m._defer_active = bool(defer_votes and m.defer_vote_accum)
        yield
    finally:
        for m in layers:
            if m._defer_active:
                m.flush_deferred_votes()
            m.clear_transient_cache()


class PrimalLoopOptimizer:
    """Manages PRIMAL P3 vote commits + fused AdamW on non-PRIMAL parameters (emb/norm/bridge/d_mul)."""

    def __init__(
        self,
        model: nn.Module,
        primal_layers: List[PrimeP3Linear],
        lr_max: float = 1.5e-3,
        lr_min: float = 1.5e-4,
        weight_decay: float = 0.05,
        vote_gain_max: float = 2.5,
        vote_gain_min: float = 1.0,
        vg_decay_start_frac: float = 0.0,
        threshold: int = 12,
        max_flip_frac: float = 0.04,
        warmup_steps: int = 30,
        total_steps: int = 150,
    ):
        self.model = model
        self.primal_layers = primal_layers
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.vote_gain_max = vote_gain_max
        self.vote_gain_min = vote_gain_min
        self.vg_decay_start_frac = float(min(max(vg_decay_start_frac, 0.0), 0.99))
        self.threshold = threshold
        self.max_flip_frac = max_flip_frac
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(1, total_steps)
        self.step_count = 0
        self.total_discrete_elems = sum(m.q_idx.numel() for m in primal_layers)

        decay_p, nodecay_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in n or "d_mul" in n or "logit" in n or "bias" in n or "alpha" in n or "gate" in n:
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

    def _schedule(self, step: int) -> Tuple[float, float]:
        if step < self.warmup_steps:
            frac = float(step + 1) / float(self.warmup_steps)
            return self.lr_max * frac, self.vote_gain_max * max(0.25, frac)
        prog = min(1.0, float(step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps)))
        c = 0.5 * (1.0 + math.cos(math.pi * prog))
        lr = self.lr_min + (self.lr_max - self.lr_min) * c
        if prog <= self.vg_decay_start_frac:
            vg = self.vote_gain_max
        else:
            vg_prog = min(1.0, (prog - self.vg_decay_start_frac) / max(1e-6, 1.0 - self.vg_decay_start_frac))
            c_vg = 0.5 * (1.0 + math.cos(math.pi * vg_prog))
            vg = self.vote_gain_min + (self.vote_gain_max - self.vote_gain_min) * c_vg
        return lr, vg

    def zero_grad(self) -> None:
        self.aux_opt.zero_grad(set_to_none=True)

    def step(self, return_flip_pct: bool = False) -> Dict[str, float]:
        lr, vg = self._schedule(self.step_count)
        for pg in self.aux_opt.param_groups:
            pg["lr"] = lr
        for m in self.primal_layers:
            m.vote_gain = vg

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.aux_opt.step()

        total_flips = 0
        for m in self.primal_layers:
            total_flips += m.commit_votes(
                threshold=self.threshold, max_frac=self.max_flip_frac, return_count=return_flip_pct
            )
        self.step_count += 1
        out = {"lr": lr, "vote_gain": vg}
        if return_flip_pct and self.total_discrete_elems > 0:
            out["flip_pct"] = 100.0 * float(total_flips) / float(self.total_discrete_elems)
        return out

    def memory_report(self) -> Dict[str, float]:
        primal_b = sum(m.persistent_bytes() for m in self.primal_layers)
        aux_p = sum(p.numel() for pg in self.aux_opt.param_groups for p in pg["params"])
        aux_b = aux_p * 12  # bf16/fp32 params + AdamW m/v
        return {
            "primal_params_m": self.total_discrete_elems / 1e6,
            "primal_state_mb": primal_b / (1024 ** 2),
            "aux_params_m": aux_p / 1e6,
            "aux_est_mb": aux_b / (1024 ** 2),
            "total_est_mb": (primal_b + aux_b) / (1024 ** 2),
            "bytes_per_primal_param": primal_b / max(1, self.total_discrete_elems),
        }
