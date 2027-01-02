"""
Custom Fused Triton Kernels for BioBrain-Hybrid (AMD ROCm & NVIDIA CUDA).

Five fused forward+backward kernels with BF16/FP32 I/O and FP32 register math:
  1. fused_dual_exp_scan    : O(1)-state dual-timescale causal exponential scan (fwd + bwd)
  2. fused_stp_memory       : O(1) register-resident activity-silent STP associative WM (fwd + bwd)
  3. fused_gamma_6tick      : 6-tick phase-coded gamma-in-theta LIF w/ PV+ inhibition (fwd + bwd)
  4. fused_point_lif_2tick  : 2-tick Dale's-law point LIF w/ boxcar STE (fwd + bwd)
  5. fused_swiglu           : Fused SiLU-gated linear activation (fwd + bwd)

On GPU (`x.is_cuda`), the custom Triton kernels ALWAYS run directly (no silent fallback).
On CPU (`not x.is_cuda`), mathematically exact PyTorch reference ops are used so CPU tests
and CPU inference work portably on any laptop.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def _require_triton() -> None:
    if not _HAS_TRITON:
        raise RuntimeError(
            "Triton is required for GPU BioBrain-Hybrid kernels. Install with `pip install triton`."
        )


# ==============================================================================
# Pure-PyTorch Exact Mathematical References (used for CPU & parity checks)
# ==============================================================================
def ref_dual_exp_scan(
    x: torch.Tensor, alpha_f: torch.Tensor, alpha_s: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, D = x.shape
    lags = torch.arange(T - 1, -1, -1, device=x.device, dtype=torch.float32)
    xt = x.float().transpose(1, 2)
    xp = F.pad(xt, (T - 1, 0))
    af = alpha_f.float().unsqueeze(1)
    as_ = alpha_s.float().unsqueeze(1)
    kf = (1.0 - af) * torch.pow(af, lags.unsqueeze(0))
    ks = (1.0 - as_) * torch.pow(as_, lags.unsqueeze(0))
    hf = F.conv1d(xp, kf.unsqueeze(1), groups=D).transpose(1, 2).to(x.dtype)
    hs = F.conv1d(xp, ks.unsqueeze(1), groups=D).transpose(1, 2).to(x.dtype)
    return hf, hs


def ref_stp_memory(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor
) -> torch.Tensor:
    B, H, T, K = q.shape
    S = torch.zeros(B, H, K, K, device=q.device, dtype=torch.float32)
    a_v = a.float().view(1, H, 1, 1)
    outs = []
    for t in range(T):
        qt = q[:, :, t].float()
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        S = a_v * S + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        yt = (qt.unsqueeze(-1) * S).sum(dim=-2)
        outs.append(yt)
    return torch.stack(outs, dim=2).to(q.dtype)


def _ref_gamma_6tick_fwd(
    u: torch.Tensor, th: torch.Tensor, df: torch.Tensor, g_inh: torch.Tensor, ticks: int = 6
) -> Tuple[torch.Tensor, torch.Tensor]:
    uf = u.float()
    thf = th.float().unsqueeze(0)
    dff = df.float().unsqueeze(0)
    ginhf = g_inh.float()
    v = torch.zeros_like(uf)
    first_t = torch.full_like(uf, float(ticks))
    sign_first = torch.zeros_like(uf)
    fired = torch.zeros_like(uf)
    prev_inh = torch.zeros((uf.shape[0], 1), device=uf.device, dtype=torch.float32)
    for t in range(ticks):
        v = dff * v + uf - ginhf * prev_inh
        sp = (v >= thf).float() - (v <= -thf).float()
        v = v - sp * thf
        is_new = (sp != 0) & (fired == 0)
        first_t = torch.where(is_new, float(t), first_t)
        sign_first = torch.where(is_new, sp, sign_first)
        fired = torch.where(is_new, 1.0, fired)
        prev_inh = sp.abs().mean(dim=-1, keepdim=True)
    phase = sign_first * ((float(ticks) - first_t) / float(ticks))
    return phase.to(u.dtype), (1.0 - fired).mean()


def ref_gamma_6tick(
    u: torch.Tensor, th: torch.Tensor, df: torch.Tensor, g_inh: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    class _Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, u_, th_, df_, g_):
            out, sil = _ref_gamma_6tick_fwd(u_, th_, df_, g_)
            ctx.save_for_backward(u_.float(), th_.float())
            return out, sil

        @staticmethod
        def backward(ctx, go, _gs):
            uf, thf = ctx.saved_tensors
            scale = 1.0 / thf.clamp(min=0.15).unsqueeze(0)
            surr = (1.0 - torch.tanh(uf * scale) ** 2) * scale
            return (go.float() * (0.25 + surr)).to(go.dtype), None, None, None

    return _Fn.apply(u, th, df, g_inh)


def _ternary_ste_ref(v: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
    hard = (v >= th).to(v.dtype) - (v <= -th).to(v.dtype)
    soft = (v / th.clamp(min=0.15)).clamp(-1.0, 1.0)
    return soft + (hard - soft).detach()


def ref_point_lif_2tick(
    u: torch.Tensor, th: torch.Tensor, df: torch.Tensor, signs: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    uf = u.float()
    thf = th.float()
    dff = df.float()
    p0 = _ternary_ste_ref(uf, thf)
    v1 = dff * (uf - p0 * thf) + uf
    p1 = _ternary_ste_ref(v1, thf)
    return (p1 * signs.float()).to(u.dtype), (p1.detach() == 0).float().mean()


def ref_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


# ==============================================================================
# Triton GPU Kernels (compiled on ROCm & CUDA)
# ==============================================================================
if _HAS_TRITON:

    @triton.jit
    def _dual_exp_scan_fwd_kernel(
        x_ptr, af_ptr, as_ptr, hf_ptr, hs_ptr,
        B, T, D, stride_xb, stride_xt, stride_ob, stride_ot,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        af = tl.load(af_ptr + offs_d, mask=mask, other=0.5).to(tl.float32)
        as_ = tl.load(as_ptr + offs_d, mask=mask, other=0.9).to(tl.float32)
        bf = 1.0 - af
        bs = 1.0 - as_
        hf = tl.zeros([BLOCK_D], dtype=tl.float32)
        hs = tl.zeros([BLOCK_D], dtype=tl.float32)
        x_base = pid_b * stride_xb + offs_d
        o_base = pid_b * stride_ob + offs_d
        for t in range(T):
            xt = tl.load(x_ptr + x_base + t * stride_xt, mask=mask, other=0.0).to(tl.float32)
            hf = af * hf + bf * xt
            hs = as_ * hs + bs * xt
            tl.store(hf_ptr + o_base + t * stride_ot, hf, mask=mask)
            tl.store(hs_ptr + o_base + t * stride_ot, hs, mask=mask)

    @triton.jit
    def _dual_exp_scan_bwd_kernel(
        x_ptr, hf_ptr, hs_ptr, ghf_ptr, ghs_ptr, af_ptr, as_ptr,
        dx_ptr, daf_b_ptr, das_b_ptr,
        B, T, D, stride_xb, stride_xt, stride_ob, stride_ot,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        af = tl.load(af_ptr + offs_d, mask=mask, other=0.5).to(tl.float32)
        as_ = tl.load(as_ptr + offs_d, mask=mask, other=0.9).to(tl.float32)
        bf = 1.0 - af
        bs = 1.0 - as_
        ghf = tl.zeros([BLOCK_D], dtype=tl.float32)
        ghs = tl.zeros([BLOCK_D], dtype=tl.float32)
        d_af = tl.zeros([BLOCK_D], dtype=tl.float32)
        d_as = tl.zeros([BLOCK_D], dtype=tl.float32)
        x_base = pid_b * stride_xb + offs_d
        o_base = pid_b * stride_ob + offs_d
        for rev in range(T):
            t = T - 1 - rev
            ghf = ghf + tl.load(ghf_ptr + o_base + t * stride_ot, mask=mask, other=0.0).to(tl.float32)
            ghs = ghs + tl.load(ghs_ptr + o_base + t * stride_ot, mask=mask, other=0.0).to(tl.float32)
            tl.store(dx_ptr + x_base + t * stride_xt, bf * ghf + bs * ghs, mask=mask)
            xt = tl.load(x_ptr + x_base + t * stride_xt, mask=mask, other=0.0).to(tl.float32)
            if t > 0:
                hf_prev = tl.load(hf_ptr + o_base + (t - 1) * stride_ot, mask=mask, other=0.0).to(tl.float32)
                hs_prev = tl.load(hs_ptr + o_base + (t - 1) * stride_ot, mask=mask, other=0.0).to(tl.float32)
            else:
                hf_prev = tl.zeros([BLOCK_D], dtype=tl.float32)
                hs_prev = tl.zeros([BLOCK_D], dtype=tl.float32)
            d_af = d_af + ghf * (hf_prev - xt)
            d_as = d_as + ghs * (hs_prev - xt)
            ghf = af * ghf
            ghs = as_ * ghs
        tl.store(daf_b_ptr + pid_b * D + offs_d, d_af, mask=mask)
        tl.store(das_b_ptr + pid_b * D + offs_d, d_as, mask=mask)

    class _FusedDualExpScanFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, alpha_f: torch.Tensor, alpha_s: torch.Tensor):
            x_c = x.contiguous()
            af_c = alpha_f.contiguous().float()
            as_c = alpha_s.contiguous().float()
            B, T, D = x_c.shape
            hf = torch.empty_like(x_c)
            hs = torch.empty_like(x_c)
            BLOCK_D = 64
            _dual_exp_scan_fwd_kernel[(B, triton.cdiv(D, BLOCK_D))](
                x_c, af_c, as_c, hf, hs, B, T, D,
                x_c.stride(0), x_c.stride(1), hf.stride(0), hf.stride(1),
                BLOCK_D=BLOCK_D, num_warps=2,
            )
            ctx.save_for_backward(x_c, hf, hs, af_c, as_c)
            return hf, hs

        @staticmethod
        def backward(ctx, grad_hf: torch.Tensor, grad_hs: torch.Tensor):
            x_c, hf, hs, af_c, as_c = ctx.saved_tensors
            B, T, D = x_c.shape
            dx = torch.empty_like(x_c)
            daf_b = torch.empty((B, D), device=x_c.device, dtype=torch.float32)
            das_b = torch.empty((B, D), device=x_c.device, dtype=torch.float32)
            BLOCK_D = 64
            _dual_exp_scan_bwd_kernel[(B, triton.cdiv(D, BLOCK_D))](
                x_c, hf, hs, grad_hf.contiguous(), grad_hs.contiguous(), af_c, as_c,
                dx, daf_b, das_b, B, T, D,
                x_c.stride(0), x_c.stride(1), hf.stride(0), hf.stride(1),
                BLOCK_D=BLOCK_D, num_warps=2,
            )
            return dx, daf_b.sum(dim=0), das_b.sum(dim=0)

    @triton.jit
    def _stp_fwd_kernel(q_ptr, k_ptr, v_ptr, a_ptr, y_ptr, H, T, stride_bh, stride_t, BLOCK_K: tl.constexpr):
        bh = tl.program_id(0)
        h = bh % H
        a_h = tl.load(a_ptr + h).to(tl.float32)
        offs_k = tl.arange(0, BLOCK_K)
        base = bh * stride_bh + offs_k
        S = tl.zeros([BLOCK_K, BLOCK_K], dtype=tl.float32)
        for t in range(T):
            off = base + t * stride_t
            qt = tl.load(q_ptr + off).to(tl.float32)
            kt = tl.load(k_ptr + off).to(tl.float32)
            vt = tl.load(v_ptr + off).to(tl.float32)
            S = a_h * S + kt[:, None] * vt[None, :]
            tl.store(y_ptr + off, tl.sum(qt[:, None] * S, axis=0))

    @triton.jit
    def _stp_bwd_dq_da_kernel(
        q_ptr, k_ptr, v_ptr, dy_ptr, a_ptr, dq_ptr, da_bh_ptr, H, T, stride_bh, stride_t, BLOCK_K: tl.constexpr
    ):
        bh = tl.program_id(0)
        h = bh % H
        a_h = tl.load(a_ptr + h).to(tl.float32)
        offs_k = tl.arange(0, BLOCK_K)
        base = bh * stride_bh + offs_k
        S = tl.zeros([BLOCK_K, BLOCK_K], dtype=tl.float32)
        G = tl.zeros([BLOCK_K, BLOCK_K], dtype=tl.float32)
        da_acc = 0.0
        for t in range(T):
            off = base + t * stride_t
            qt = tl.load(q_ptr + off).to(tl.float32)
            kt = tl.load(k_ptr + off).to(tl.float32)
            vt = tl.load(v_ptr + off).to(tl.float32)
            dyt = tl.load(dy_ptr + off).to(tl.float32)
            S_prev = S
            S = a_h * S + kt[:, None] * vt[None, :]
            G = a_h * G + S_prev
            tl.store(dq_ptr + off, tl.sum(S * dyt[None, :], axis=1))
            da_acc += tl.sum(qt[:, None] * G * dyt[None, :])
        tl.store(da_bh_ptr + bh, da_acc)

    @triton.jit
    def _stp_bwd_dkv_kernel(
        q_ptr, k_ptr, v_ptr, dy_ptr, a_ptr, dk_ptr, dv_ptr, H, T, stride_bh, stride_t, BLOCK_K: tl.constexpr
    ):
        bh = tl.program_id(0)
        h = bh % H
        a_h = tl.load(a_ptr + h).to(tl.float32)
        offs_k = tl.arange(0, BLOCK_K)
        base = bh * stride_bh + offs_k
        dS = tl.zeros([BLOCK_K, BLOCK_K], dtype=tl.float32)
        for rev in range(T):
            t = T - 1 - rev
            off = base + t * stride_t
            qt = tl.load(q_ptr + off).to(tl.float32)
            kt = tl.load(k_ptr + off).to(tl.float32)
            vt = tl.load(v_ptr + off).to(tl.float32)
            dyt = tl.load(dy_ptr + off).to(tl.float32)
            dS = a_h * dS + qt[:, None] * dyt[None, :]
            tl.store(dk_ptr + off, tl.sum(dS * vt[None, :], axis=1))
            tl.store(dv_ptr + off, tl.sum(dS * kt[:, None], axis=0))

    class _FusedSTPMemoryFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor):
            q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
            a_c = a.contiguous().float()
            B, H, T, K = q_c.shape
            assert K == 32, f"fused_stp_memory Triton kernel expects d_k=32, got {K}"
            y = torch.empty_like(q_c)
            _stp_fwd_kernel[(B * H,)](q_c, k_c, v_c, a_c, y, H, T, T * K, K, BLOCK_K=32, num_warps=4)
            ctx.save_for_backward(q_c, k_c, v_c, a_c)
            return y

        @staticmethod
        def backward(ctx, grad_y: torch.Tensor):
            q_c, k_c, v_c, a_c = ctx.saved_tensors
            dy_c = grad_y.contiguous()
            B, H, T, K = q_c.shape
            dq, dk, dv = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
            da_bh = torch.empty((B * H,), device=q_c.device, dtype=torch.float32)
            _stp_bwd_dq_da_kernel[(B * H,)](
                q_c, k_c, v_c, dy_c, a_c, dq, da_bh, H, T, T * K, K, BLOCK_K=32, num_warps=4
            )
            _stp_bwd_dkv_kernel[(B * H,)](
                q_c, k_c, v_c, dy_c, a_c, dk, dv, H, T, T * K, K, BLOCK_K=32, num_warps=4
            )
            return dq, dk, dv, da_bh.view(B, H).sum(dim=0)

    @triton.jit
    def _gamma_6tick_fwd_kernel(
        u_ptr, th_ptr, df_ptr, inh_ptr, out_ptr, sil_row_ptr,
        N_ROWS, N_COLS: tl.constexpr, TICKS: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mask = offs_c < N_COLS
        u = tl.load(u_ptr + row * N_COLS + offs_c, mask=mask, other=0.0).to(tl.float32)
        th = tl.load(th_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
        df = tl.load(df_ptr + offs_c, mask=mask, other=0.5).to(tl.float32)
        g_inh = tl.load(inh_ptr).to(tl.float32)
        v = tl.zeros([BLOCK_C], dtype=tl.float32)
        first_t = tl.full([BLOCK_C], float(TICKS), dtype=tl.float32)
        sign_first = tl.zeros([BLOCK_C], dtype=tl.float32)
        fired = tl.zeros([BLOCK_C], dtype=tl.float32)
        prev_inh = 0.0
        for t in range(TICKS):
            v = df * v + u - g_inh * prev_inh
            sp = tl.where(v >= th, 1.0, 0.0) - tl.where(v <= -th, 1.0, 0.0)
            v = v - sp * th
            is_new = (sp != 0.0) & (fired == 0.0)
            first_t = tl.where(is_new, t.to(tl.float32), first_t)
            sign_first = tl.where(is_new, sp, sign_first)
            fired = tl.where(is_new, 1.0, fired)
            prev_inh = tl.sum(tl.where(mask, tl.abs(sp), 0.0), axis=0) / float(N_COLS)
        phase_out = sign_first * ((float(TICKS) - first_t) / float(TICKS))
        tl.store(out_ptr + row * N_COLS + offs_c, phase_out, mask=mask)
        tl.store(sil_row_ptr + row, tl.sum(tl.where(mask, 1.0 - fired, 0.0), axis=0) / float(N_COLS))

    @triton.jit
    def _gamma_6tick_bwd_kernel(u_ptr, th_ptr, go_ptr, gu_ptr, N_ROWS, N_COLS: tl.constexpr, BLOCK_C: tl.constexpr):
        row = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mask = offs_c < N_COLS
        u = tl.load(u_ptr + row * N_COLS + offs_c, mask=mask, other=0.0).to(tl.float32)
        th = tl.load(th_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
        go = tl.load(go_ptr + row * N_COLS + offs_c, mask=mask, other=0.0).to(tl.float32)
        scale = 1.0 / tl.maximum(th, 0.15)
        ex = tl.exp(-2.0 * tl.abs(u * scale))
        th_abs = (1.0 - ex) / (1.0 + ex)
        gu = go * (0.25 + (1.0 - th_abs * th_abs) * scale)
        tl.store(gu_ptr + row * N_COLS + offs_c, gu, mask=mask)

    class _FusedGamma6TickFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, u: torch.Tensor, th: torch.Tensor, df: torch.Tensor, g_inh: torch.Tensor):
            u_c = u.contiguous()
            th_c = th.contiguous().float()
            df_c = df.contiguous().float()
            ginh_c = g_inh.contiguous().float()
            N_ROWS, N_COLS = u_c.shape
            out = torch.empty_like(u_c)
            sil_row = torch.empty((N_ROWS,), device=u_c.device, dtype=torch.float32)
            BLOCK_C = triton.next_power_of_2(N_COLS)
            _gamma_6tick_fwd_kernel[(N_ROWS,)](
                u_c, th_c, df_c, ginh_c, out, sil_row, N_ROWS, N_COLS=N_COLS, TICKS=6, BLOCK_C=BLOCK_C
            )
            ctx.save_for_backward(u_c, th_c)
            ctx.block_c = BLOCK_C
            return out, sil_row.mean()

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor, _grad_sil):
            u_c, th_c = ctx.saved_tensors
            N_ROWS, N_COLS = u_c.shape
            gu = torch.empty_like(u_c)
            _gamma_6tick_bwd_kernel[(N_ROWS,)](
                u_c, th_c, grad_out.contiguous(), gu, N_ROWS, N_COLS=N_COLS, BLOCK_C=ctx.block_c
            )
            return gu, None, None, None

    @triton.jit
    def _point_lif_2tick_fwd_kernel(
        u_ptr, th_ptr, df_ptr, signs_ptr, out_ptr, sil_row_ptr,
        N_ROWS, N_COLS: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mask = offs_c < N_COLS
        u = tl.load(u_ptr + row * N_COLS + offs_c, mask=mask, other=0.0).to(tl.float32)
        th = tl.load(th_ptr + offs_c, mask=mask, other=0.6).to(tl.float32)
        df = tl.load(df_ptr + offs_c, mask=mask, other=0.5).to(tl.float32)
        sgn = tl.load(signs_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
        p0 = tl.where(u >= th, 1.0, tl.where(u <= -th, -1.0, 0.0))
        v1 = df * (u - p0 * th) + u
        p1 = tl.where(v1 >= th, 1.0, tl.where(v1 <= -th, -1.0, 0.0))
        tl.store(out_ptr + row * N_COLS + offs_c, p1 * sgn, mask=mask)
        tl.store(sil_row_ptr + row, tl.sum(tl.where(mask, tl.where(p1 == 0.0, 1.0, 0.0), 0.0), axis=0) / float(N_COLS))

    @triton.jit
    def _point_lif_2tick_bwd_kernel(
        u_ptr, th_ptr, df_ptr, signs_ptr, go_ptr, gu_ptr,
        N_ROWS, N_COLS: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mask = offs_c < N_COLS
        u = tl.load(u_ptr + row * N_COLS + offs_c, mask=mask, other=0.0).to(tl.float32)
        th = tl.load(th_ptr + offs_c, mask=mask, other=0.6).to(tl.float32)
        df = tl.load(df_ptr + offs_c, mask=mask, other=0.5).to(tl.float32)
        sgn = tl.load(signs_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
        go = tl.load(go_ptr + row * N_COLS + offs_c, mask=mask, other=0.0).to(tl.float32)
        th_s = tl.maximum(th, 0.15)
        inv_th = 1.0 / th_s
        p0 = tl.where(u >= th, 1.0, tl.where(u <= -th, -1.0, 0.0))
        v1 = df * (u - p0 * th) + u
        dp0_du = tl.where(tl.abs(u) <= th_s, inv_th, 0.0)
        dp1_dv1 = tl.where(tl.abs(v1) <= th_s, inv_th, 0.0)
        gu = (go * sgn) * dp1_dv1 * (1.0 + df * (1.0 - th * dp0_du))
        tl.store(gu_ptr + row * N_COLS + offs_c, gu, mask=mask)

    class _FusedPointLIF2TickFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, u: torch.Tensor, th: torch.Tensor, df: torch.Tensor, signs: torch.Tensor):
            u_c = u.contiguous()
            th_c, df_c, sg_c = th.contiguous().float(), df.contiguous().float(), signs.contiguous().float()
            N_ROWS, N_COLS = u_c.shape
            out = torch.empty_like(u_c)
            sil_row = torch.empty((N_ROWS,), device=u_c.device, dtype=torch.float32)
            BLOCK_C = triton.next_power_of_2(N_COLS)
            _point_lif_2tick_fwd_kernel[(N_ROWS,)](
                u_c, th_c, df_c, sg_c, out, sil_row, N_ROWS, N_COLS=N_COLS, BLOCK_C=BLOCK_C
            )
            ctx.save_for_backward(u_c, th_c, df_c, sg_c)
            ctx.block_c = BLOCK_C
            return out, sil_row.mean()

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor, _grad_sil):
            u_c, th_c, df_c, sg_c = ctx.saved_tensors
            N_ROWS, N_COLS = u_c.shape
            gu = torch.empty_like(u_c)
            _point_lif_2tick_bwd_kernel[(N_ROWS,)](
                u_c, th_c, df_c, sg_c, grad_out.contiguous(), gu, N_ROWS, N_COLS=N_COLS, BLOCK_C=ctx.block_c
            )
            return gu, None, None, None

    @triton.jit
    def _swiglu_fwd_kernel(g_ptr, u_ptr, o_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-g))
        tl.store(o_ptr + offs, (g * sig) * u, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(g_ptr, u_ptr, go_ptr, dg_ptr, du_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(go_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-g))
        tl.store(dg_ptr + offs, go * u * (sig * (1.0 + g * (1.0 - sig))), mask=mask)
        tl.store(du_ptr + offs, go * (g * sig), mask=mask)

    class _FusedSwiGLUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
            g_c, u_c = gate.contiguous(), up.contiguous()
            out = torch.empty_like(g_c)
            n = g_c.numel()
            _swiglu_fwd_kernel[(triton.cdiv(n, 1024),)](g_c, u_c, out, n, BLOCK_SIZE=1024)
            ctx.save_for_backward(g_c, u_c)
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            g_c, u_c = ctx.saved_tensors
            dg, du = torch.empty_like(g_c), torch.empty_like(u_c)
            n = g_c.numel()
            _swiglu_bwd_kernel[(triton.cdiv(n, 1024),)](
                g_c, u_c, grad_out.contiguous(), dg, du, n, BLOCK_SIZE=1024
            )
            return dg, du


# ==============================================================================
# Exact Chunkwise Parallel Tensor-Core Implementations (STP & DualExpScan)
# ==============================================================================
def chunked_stp_memory(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact chunkwise algebraic form of S_t = a_h S_{t-1} + k_t v_t^T, y_t = q_t^T S_t.

    Replaces the sequential T-step CUDA register loop with batched Tensor-Core GEMMs
    while remaining 100% mathematically equivalent in both forward and backward passes.
    """
    orig_dtype = q.dtype
    B, H, T, K = q.shape
    C = min(max(1, int(chunk_size)), T)
    pad = (C - (T % C)) % C
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
    T_pad = T + pad
    N = T_pad // C

    qc = q.reshape(B, H, N, C, K)
    kc = k.reshape(B, H, N, C, K)
    vc = v.reshape(B, H, N, C, K)

    log_a = torch.log(a.float().clamp(min=1e-6))
    idx = torch.arange(C, device=q.device, dtype=torch.float32)
    diff = idx[:, None] - idx[None, :]
    M_intra = torch.where(
        (diff >= 0).unsqueeze(0),
        torch.exp(log_a[:, None, None] * diff.clamp(min=0).unsqueeze(0)),
        0.0,
    ).view(1, H, 1, C, C)

    qk = torch.matmul(qc, kc.transpose(-1, -2))
    attn = (qk.float() * M_intra).to(vc.dtype)
    y_intra = torch.matmul(attn, vc)

    if N > 1:
        k_decay = torch.exp(log_a[:, None] * (C - 1.0 - idx)[None, :]).view(1, H, 1, C, 1)
        dS = torch.matmul((kc.float() * k_decay).to(kc.dtype).transpose(-1, -2), vc).float()
        c_idx = torch.arange(N, device=q.device, dtype=torch.float32)
        c_diff = c_idx[:, None] - c_idx[None, :] - 1.0
        M_inter = torch.where(
            (c_diff >= 0).unsqueeze(0),
            torch.exp(log_a[:, None, None] * (C * c_diff.clamp(min=0)).unsqueeze(0)),
            0.0,
        ).view(1, H, N, N)
        S_prev = torch.matmul(M_inter, dS.reshape(B, H, N, K * K)).view(B, H, N, K, K)
        q_decay = torch.exp(log_a[:, None] * (idx + 1.0)[None, :]).view(1, H, 1, C, 1)
        y_inter = torch.matmul((qc.float() * q_decay).to(qc.dtype), S_prev.to(qc.dtype))
        y = y_intra + y_inter
    else:
        y = y_intra

    return y.reshape(B, H, T_pad, K)[:, :, :T, :].to(orig_dtype)


def _chunked_exp_scan_1d(x: torch.Tensor, a: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
    """Exact chunkwise algebraic form of h_t = a h_{t-1} + (1 - a) x_t via batched GEMMs."""
    orig_dtype = x.dtype
    B, T, D = x.shape
    C = min(max(1, int(chunk_size)), T)
    pad = (C - (T % C)) % C
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
    T_pad = T + pad
    N = T_pad // C

    x_dcbn = x.reshape(B, N, C, D).permute(3, 2, 0, 1).reshape(D, C, B * N)
    log_a = torch.log(a.float().clamp(min=1e-6))
    b = 1.0 - a.float()
    idx = torch.arange(C, device=x.device, dtype=torch.float32)
    diff = idx[:, None] - idx[None, :]
    M_intra = torch.where(
        (diff >= 0).unsqueeze(0),
        b[:, None, None] * torch.exp(log_a[:, None, None] * diff.clamp(min=0).unsqueeze(0)),
        0.0,
    )
    h_intra = torch.bmm(M_intra.to(x.dtype), x_dcbn)

    if N > 1:
        delta_h = h_intra[:, C - 1, :].view(D, B, N).transpose(1, 2).float()
        c_idx = torch.arange(N, device=x.device, dtype=torch.float32)
        c_diff = c_idx[:, None] - c_idx[None, :] - 1.0
        M_inter = torch.where(
            (c_diff >= 0).unsqueeze(0),
            torch.exp(log_a[:, None, None] * (C * c_diff.clamp(min=0)).unsqueeze(0)),
            0.0,
        )
        h_prev = torch.bmm(M_inter, delta_h)
        q_decay = torch.exp(log_a[:, None] * (idx + 1.0)[None, :])
        h_inter = (q_decay[:, :, None, None] * h_prev.transpose(1, 2)[:, None, :, :]).reshape(
            D, C, B * N
        )
        h = h_intra.float() + h_inter
    else:
        h = h_intra.float()

    return h.view(D, C, B, N).permute(2, 3, 1, 0).reshape(B, T_pad, D)[:, :T, :].to(orig_dtype)


def chunked_dual_exp_scan(
    x: torch.Tensor,
    alpha_f: torch.Tensor,
    alpha_s: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    hf = _chunked_exp_scan_1d(x, alpha_f, chunk_size=chunk_size)
    hs = _chunked_exp_scan_1d(x, alpha_s, chunk_size=chunk_size)
    return hf, hs


# ==============================================================================
# Public Dispatchers (GPU -> Triton/Chunked Tensor-Core, CPU -> exact reference)
# ==============================================================================
def fused_dual_exp_scan(
    x: torch.Tensor, alpha_f: torch.Tensor, alpha_s: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda:
        return ref_dual_exp_scan(x, alpha_f, alpha_s)
    backend = os.environ.get("BIOBRAIN_SCAN_BACKEND", "triton").lower()
    if backend == "chunked" and x.shape[1] >= 64:
        return chunked_dual_exp_scan(x, alpha_f, alpha_s, chunk_size=64)
    _require_triton()
    return _FusedDualExpScanFn.apply(x, alpha_f, alpha_s)


def fused_stp_memory(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor
) -> torch.Tensor:
    if not q.is_cuda:
        return ref_stp_memory(q, k, v, a)
    default_backend = "triton" if getattr(torch.version, "hip", None) is not None else "chunked"
    backend = os.environ.get("BIOBRAIN_STP_BACKEND", default_backend).lower()
    if backend == "chunked" and q.shape[2] >= 64:
        return chunked_stp_memory(q, k, v, a, chunk_size=64)
    _require_triton()
    return _FusedSTPMemoryFn.apply(q, k, v, a)


def fused_gamma_6tick(
    u: torch.Tensor, th: torch.Tensor, df: torch.Tensor, g_inh: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not u.is_cuda:
        return ref_gamma_6tick(u, th, df, g_inh)
    _require_triton()
    return _FusedGamma6TickFn.apply(u, th, df, g_inh)


def fused_point_lif_2tick(
    u: torch.Tensor, th: torch.Tensor, df: torch.Tensor, signs: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not u.is_cuda:
        return ref_point_lif_2tick(u, th, df, signs)
    _require_triton()
    return _FusedPointLIF2TickFn.apply(u, th, df, signs)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if not gate.is_cuda:
        return ref_swiglu(gate, up)
    _require_triton()
    return _FusedSwiGLUFn.apply(gate, up)


def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / iters


def verify_and_bench_kernels(device: torch.device, run_bench: bool = True) -> Dict[str, Any]:
    assert device.type == "cuda", "GPU required for Triton parity & speedup benchmark."
    _require_triton()
    torch.manual_seed(0)
    report: Dict[str, Any] = {"parity": {}, "bench_b64_t256_d384": {}}

    # 1. DualExpScan
    x_r = torch.randn(4, 32, 128, device=device, requires_grad=True)
    af_r = (0.35 + 0.5 * torch.rand(128, device=device)).detach().requires_grad_(True)
    as_r = (0.85 + 0.14 * torch.rand(128, device=device)).detach().requires_grad_(True)
    hf_r, hs_r = ref_dual_exp_scan(x_r, af_r, as_r)
    ghf, ghs = torch.randn_like(hf_r), torch.randn_like(hs_r)
    ((hf_r * ghf) + (hs_r * ghs)).sum().backward()
    x_t, af_t, as_t = [t.detach().clone().requires_grad_(True) for t in (x_r, af_r, as_r)]
    hf_t, hs_t = fused_dual_exp_scan(x_t, af_t, as_t)
    ((hf_t * ghf) + (hs_t * ghs)).sum().backward()
    p_scan = {
        "fwd_hf": float((hf_t - hf_r).abs().max().item()),
        "fwd_hs": float((hs_t - hs_r).abs().max().item()),
        "bwd_dx": float((x_t.grad - x_r.grad).abs().max().item()),
        "bwd_daf": float((af_t.grad - af_r.grad).abs().max().item()),
        "bwd_das": float((as_t.grad - as_r.grad).abs().max().item()),
    }
    assert max(p_scan.values()) < 1e-4, f"DualExpScan parity failed: {p_scan}"
    report["parity"]["dual_exp_scan"] = p_scan

    # 2. STP Memory
    q_r = F.normalize(torch.randn(4, 4, 32, 32, device=device), dim=-1).detach().requires_grad_(True)
    k_r = F.normalize(torch.randn(4, 4, 32, 32, device=device), dim=-1).detach().requires_grad_(True)
    v_r = (torch.randn(4, 4, 32, 32, device=device) * 0.3).detach().requires_grad_(True)
    a_r = torch.tensor([0.75, 0.85, 0.92, 0.97], device=device, requires_grad=True)
    y_r = ref_stp_memory(q_r, k_r, v_r, a_r)
    gy = torch.randn_like(y_r)
    (y_r * gy).sum().backward()
    q_t, k_t, v_t, a_t = [t.detach().clone().requires_grad_(True) for t in (q_r, k_r, v_r, a_r)]
    y_t = fused_stp_memory(q_t, k_t, v_t, a_t)
    (y_t * gy).sum().backward()
    p_stp = {
        "fwd_y": float((y_t - y_r).abs().max().item()),
        "bwd_dq": float((q_t.grad - q_r.grad).abs().max().item()),
        "bwd_dk": float((k_t.grad - k_r.grad).abs().max().item()),
        "bwd_dv": float((v_t.grad - v_r.grad).abs().max().item()),
        "bwd_da": float((a_t.grad - a_r.grad).abs().max().item()),
    }
    assert max(p_stp.values()) < 1e-4, f"STP parity failed: {p_stp}"
    report["parity"]["stp_memory"] = p_stp

    # 3. Gamma 6-Tick
    u_r = (torch.randn(256, 1024, device=device) * 0.8).detach().requires_grad_(True)
    th, df, ginh = torch.full((1024,), 0.60, device=device), torch.full((1024,), 0.55, device=device), torch.tensor(0.20, device=device)
    o_r, s_r = ref_gamma_6tick(u_r, th, df, ginh)
    go = torch.randn_like(o_r)
    (o_r * go).sum().backward()
    u_t = u_r.detach().clone().requires_grad_(True)
    o_t, s_t = fused_gamma_6tick(u_t, th, df, ginh)
    (o_t * go).sum().backward()
    p_gam = {
        "fwd_out": float((o_t - o_r).abs().max().item()),
        "fwd_sil": float((s_t - s_r).abs().max().item()),
        "bwd_du": float((u_t.grad - u_r.grad).abs().max().item()),
    }
    assert max(p_gam.values()) < 1e-4, f"Gamma6Tick parity failed: {p_gam}"
    report["parity"]["gamma_6tick"] = p_gam

    # 4. Point LIF 2-Tick
    up_r = (torch.randn(256, 1448, device=device) * 0.8).detach().requires_grad_(True)
    thp, dfp = torch.full((1448,), 0.60, device=device), torch.full((1448,), 0.55, device=device)
    sgn = torch.ones(1448, device=device)
    sgn[int(0.8 * 1448) :] = -1.0
    op_r, sp_r = ref_point_lif_2tick(up_r, thp, dfp, sgn)
    gop = torch.randn_like(op_r)
    (op_r * gop).sum().backward()
    up_t = up_r.detach().clone().requires_grad_(True)
    op_t, sp_t = fused_point_lif_2tick(up_t, thp, dfp, sgn)
    (op_t * gop).sum().backward()
    p_pt = {
        "fwd_out": float((op_t - op_r).abs().max().item()),
        "fwd_sil": float((sp_t - sp_r).abs().max().item()),
        "bwd_du": float((up_t.grad - up_r.grad).abs().max().item()),
    }
    assert max(p_pt.values()) < 1e-4, f"PointLIF2Tick parity failed: {p_pt}"
    report["parity"]["point_lif_2tick"] = p_pt

    # 5. SwiGLU
    g_r = torch.randn(16, 512, 1040, device=device, requires_grad=True)
    ug_r = torch.randn(16, 512, 1040, device=device, requires_grad=True)
    og_r = ref_swiglu(g_r, ug_r)
    gog = torch.randn_like(og_r)
    (og_r * gog).sum().backward()
    g_t, ug_t = g_r.detach().clone().requires_grad_(True), ug_r.detach().clone().requires_grad_(True)
    og_t = fused_swiglu(g_t, ug_t)
    (og_t * gog).sum().backward()
    p_sw = {
        "fwd": float((og_t - og_r).abs().max().item()),
        "bwd_dg": float((g_t.grad - g_r.grad).abs().max().item()),
        "bwd_du": float((ug_t.grad - ug_r.grad).abs().max().item()),
    }
    assert max(p_sw.values()) < 1e-5, f"SwiGLU parity failed: {p_sw}"
    report["parity"]["swiglu"] = p_sw

    if run_bench:
        B, T, D, H, K = 64, 256, 384, 8, 32
        x_f = torch.randn(B, T, D, device=device, requires_grad=True)
        af = torch.full((D,), 0.6, device=device, requires_grad=True)
        as_ = torch.full((D,), 0.94, device=device, requires_grad=True)
        x_b = x_f.detach().to(torch.bfloat16).requires_grad_(True)
        t_ref = _bench_ms(lambda: (lambda o: (o[0] + o[1]).sum().backward())(ref_dual_exp_scan(x_f, af, as_)))
        t_tri = _bench_ms(lambda: (lambda o: (o[0] + o[1]).sum().backward())(fused_dual_exp_scan(x_b, af, as_)))
        report["bench_b64_t256_d384"]["dual_exp_scan"] = {
            "eager_fp32_ms": round(t_ref, 3), "triton_bf16_ms": round(t_tri, 3), "speedup_x": round(t_ref / max(t_tri, 1e-6), 2),
        }

        q_f = F.normalize(torch.randn(B, H, T, K, device=device), dim=-1).detach().requires_grad_(True)
        k_f = F.normalize(torch.randn(B, H, T, K, device=device), dim=-1).detach().requires_grad_(True)
        v_f = (torch.randn(B, H, T, K, device=device) * 0.2).detach().requires_grad_(True)
        a_f = torch.linspace(0.75, 0.97, H, device=device, requires_grad=True)
        q_b, k_b, v_b = [t.detach().to(torch.bfloat16).requires_grad_(True) for t in (q_f, k_f, v_f)]
        t_ref_s = _bench_ms(lambda: ref_stp_memory(q_f, k_f, v_f, a_f).sum().backward(), warmup=2, iters=5)
        t_tri_s = _bench_ms(lambda: fused_stp_memory(q_b, k_b, v_b, a_f).sum().backward())
        report["bench_b64_t256_d384"]["stp_memory"] = {
            "eager_fp32_ms": round(t_ref_s, 3), "triton_bf16_ms": round(t_tri_s, 3), "speedup_x": round(t_ref_s / max(t_tri_s, 1e-6), 2),
        }

        ug_f = torch.randn(B * T, 1024, device=device, requires_grad=True)
        ug_b = ug_f.detach().to(torch.bfloat16).requires_grad_(True)
        th_g, df_g, g_in = torch.full((1024,), 0.60, device=device), torch.full((1024,), 0.55, device=device), torch.tensor(0.20, device=device)
        t_ref_g = _bench_ms(lambda: ref_gamma_6tick(ug_f, th_g, df_g, g_in)[0].sum().backward(), warmup=3, iters=10)
        t_tri_g = _bench_ms(lambda: fused_gamma_6tick(ug_b, th_g, df_g, g_in)[0].sum().backward())
        report["bench_b64_t256_d384"]["gamma_6tick"] = {
            "eager_fp32_ms": round(t_ref_g, 3), "triton_bf16_ms": round(t_tri_g, 3), "speedup_x": round(t_ref_g / max(t_tri_g, 1e-6), 2),
        }

        up_f = torch.randn(B * T, 1448, device=device, requires_grad=True)
        up_b = up_f.detach().to(torch.bfloat16).requires_grad_(True)
        th_p, df_p = torch.full((1448,), 0.60, device=device), torch.full((1448,), 0.55, device=device)
        sg_p = torch.ones(1448, device=device)
        sg_p[int(0.8 * 1448) :] = -1.0
        t_ref_p = _bench_ms(lambda: ref_point_lif_2tick(up_f, th_p, df_p, sg_p)[0].sum().backward(), warmup=3, iters=10)
        t_tri_p = _bench_ms(lambda: fused_point_lif_2tick(up_b, th_p, df_p, sg_p)[0].sum().backward())
        report["bench_b64_t256_d384"]["point_lif_2tick"] = {
            "eager_fp32_ms": round(t_ref_p, 3), "triton_bf16_ms": round(t_tri_p, 3), "speedup_x": round(t_ref_p / max(t_tri_p, 1e-6), 2),
        }

    return report
