"""
Echo-2 (Etz Chaim) — 3-Pillar Kabbalistic Tree-of-Life BioBrain Architecture.

Design goals over Echo-1 (BioBrain-Hybrid loop_150m / loop_1b):
  1. Speed-first fused GEMMs & halved critical-path depth:
     Left Pillar (Exact CA3 GQA) || Right Pillar (Fused O(1) STP + Scan) run in parallel.
  2. Clean specialization: exact symbolic/copy attention stays on the Left Pillar
     (Binah -> Gevurah -> Hod); continuous associative STP memory stays on the Right Pillar
     (Chokhmah -> Chesed -> Netzach).
  3. Hidden 11th node Da'at: unified O(1) Gist Memory + VICReg JEPA latent bottleneck.
  4. Central hub Tiferet: recurrent FastKAN workspace balancing Chesed (expansion) and
     Gevurah (critique) across 2 passes (Lightning Flash -> Serpent Feedback).
  5. All 22 Tree-of-Life paths implemented as lightweight inspectable residual routers/gates
     (<0.05% parameters, zero extra KV cache).
  6. Static-shape cached decode (index_copy_ + bool attn_mask) ready for torch.compile /
     CUDA-HIP graphs, plus exact parallel prefill_cache() from Day 1.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .kernels import fused_dual_exp_scan, fused_stp_memory
from .loop_bridge import FastKANRecurrenceBridge


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


@dataclass
class Echo2Config:
    vocab_size: int = 49152
    d_model: int = 768
    n_heads_ca3: int = 12
    kv_heads_ca3: int = 4
    stp_heads: int = 20
    stp_dk: int = 32
    ffn_hidden: int = 4608
    ffn_core: int = 5120
    daat_rank: int = 192
    bridge_rank: int = 192
    bridge_grid: int = 8
    loop_passes: int = 2
    max_seq_len: int = 2048
    tied_embeddings: bool = True
    ce_chunk_toks: int = 2048
    logit_softcap: float = 30.0
    norm_eps: float = 1e-6

    @property
    def emb_dim(self) -> int:
        return self.d_model

    def to_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "Echo2Config":
        data = json.loads(Path(path).read_text())
        return cls(**data)

    @classmethod
    def from_preset(cls, name: str) -> "Echo2Config":
        key = name.lower().strip()
        if key in ("etz_150m", "echo2_150m", "150m"):
            return cls()
        if key in ("etz_1b", "echo2_1b", "1b"):
            return cls(
                vocab_size=49152,
                d_model=2560,
                n_heads_ca3=20,
                kv_heads_ca3=4,
                stp_heads=48,
                stp_dk=32,
                ffn_hidden=10880,
                ffn_core=11904,
                daat_rank=512,
                bridge_rank=512,
                bridge_grid=8,
                loop_passes=2,
                max_seq_len=4096,
                tied_embeddings=True,
                ce_chunk_toks=2048,
                logit_softcap=30.0,
            )
        if key in ("etz_tiny", "tiny"):
            return cls(
                vocab_size=256,
                d_model=64,
                n_heads_ca3=4,
                kv_heads_ca3=2,
                stp_heads=4,
                stp_dk=8,
                ffn_hidden=128,
                ffn_core=160,
                daat_rank=16,
                bridge_rank=16,
                bridge_grid=4,
                loop_passes=2,
                max_seq_len=128,
                tied_embeddings=True,
                ce_chunk_toks=64,
            )
        raise ValueError(f"Unknown Echo-2 preset '{name}'. Choose from: etz_150m, etz_1b, etz_tiny.")


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


class FusedSwiGLU(nn.Module):
    """Single gate+up GEMM SwiGLU (fewer kernel launches than split gate/up)."""

    def __init__(self, d_model: int, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.norm = RMSNorm(d_model, eps=eps)
        self.hidden = hidden
        self.w_gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.w_gate_up(self.norm(x))
        g, u = gu.chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class DualExpScan(nn.Module):
    """O(1)-state dual-timescale causal exponential scan (fast + slow streams)."""

    def __init__(self, d: int):
        super().__init__()
        self.logit_fast = nn.Parameter(torch.linspace(-1.0, 1.0, d))
        self.logit_slow = nn.Parameter(torch.linspace(-0.5, 1.8, d))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha_f = 0.35 + 0.50 * torch.sigmoid(self.logit_fast.float())
        alpha_s = 0.85 + 0.142 * torch.sigmoid(self.logit_slow.float())
        return fused_dual_exp_scan(x, alpha_f, alpha_s)

    def step(
        self, x_1: torch.Tensor, hf: torch.Tensor, hs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha_f = 0.35 + 0.50 * torch.sigmoid(self.logit_fast.float())
        alpha_s = 0.85 + 0.142 * torch.sigmoid(self.logit_slow.float())
        xt = x_1[:, 0, :].float()
        hf_new = alpha_f * hf + (1.0 - alpha_f) * xt
        hs_new = alpha_s * hs + (1.0 - alpha_s) * xt
        return hf_new.unsqueeze(1).to(x_1.dtype), hs_new.unsqueeze(1).to(x_1.dtype), hf_new, hs_new


class FusedSTPMemory(nn.Module):
    """Activity-silent O(1) STP with a single fused q/k/v/gate projection GEMM."""

    def __init__(self, d_model: int, n_heads: int = 20, d_k: int = 32, eps: float = 1e-6):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.inner = n_heads * d_k
        self.norm = RMSNorm(d_model, eps=eps)
        self.w_qkvg = nn.Linear(d_model, 3 * self.inner + n_heads, bias=False)
        self.depl_bias = nn.Parameter(torch.full((n_heads,), 0.5))
        self.w_out = nn.Linear(self.inner, d_model, bias=False)
        self.decay_logit = nn.Parameter(torch.linspace(0.2, 2.3, n_heads))

    def _split_qkvg(self, h: torch.Tensor):
        qkvg = self.w_qkvg(h)
        q, k, v, g_raw = torch.split(qkvg, [self.inner, self.inner, self.inner, self.n_heads], dim=-1)
        return q, k, v, g_raw + self.depl_bias

    def forward(self, x: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        if zero_stp:
            return torch.zeros_like(x)
        B, T, _ = x.shape
        H, K = self.n_heads, self.d_k
        h = self.norm(x)
        q, k, v, g_raw = self._split_qkvg(h)
        q = F.normalize(q.view(B, T, H, K), dim=-1, eps=1e-5)
        k = F.normalize(k.view(B, T, H, K), dim=-1, eps=1e-5)
        v = v.view(B, T, H, K)
        g = torch.sigmoid(g_raw).unsqueeze(-1)
        a = 0.72 + 0.265 * torch.sigmoid(self.decay_logit.float())
        v_scale = torch.sqrt((1.0 - a).clamp(min=1e-4)).view(1, 1, H, 1).to(h.dtype)
        v_eff = v * g.to(h.dtype) * v_scale
        y = fused_stp_memory(q.transpose(1, 2), k.transpose(1, 2), v_eff.transpose(1, 2), a)
        return self.w_out(y.transpose(1, 2).contiguous().view(B, T, self.inner))

    def prefill(self, x: torch.Tensor, zero_stp: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        H, K = self.n_heads, self.d_k
        if zero_stp:
            return (
                torch.zeros_like(x),
                torch.zeros(B, H, K, K, device=x.device, dtype=torch.float32),
            )
        h = self.norm(x)
        q, k, v, g_raw = self._split_qkvg(h)
        q = F.normalize(q.view(B, T, H, K), dim=-1, eps=1e-5)
        k = F.normalize(k.view(B, T, H, K), dim=-1, eps=1e-5)
        v = v.view(B, T, H, K)
        g = torch.sigmoid(g_raw).unsqueeze(-1)
        a = 0.72 + 0.265 * torch.sigmoid(self.decay_logit.float())
        v_scale = torch.sqrt((1.0 - a).clamp(min=1e-4)).view(1, 1, H, 1).to(h.dtype)
        v_eff = v * g.to(h.dtype) * v_scale
        q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v_eff.transpose(1, 2)
        y = fused_stp_memory(q_h, k_h, v_h, a)
        out = self.w_out(y.transpose(1, 2).contiguous().view(B, T, self.inner))
        exps = torch.arange(T - 1, -1, -1, device=x.device, dtype=torch.float32)
        dec = (a.view(1, H, 1) ** exps.view(1, 1, T)).unsqueeze(-1)
        S_final = torch.matmul((k_h.float() * dec).transpose(-1, -2), v_h.float())
        return out, S_final

    def step(
        self, x_1: torch.Tensor, S: torch.Tensor, zero_stp: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if zero_stp:
            return torch.zeros_like(x_1), S
        B, _, _ = x_1.shape
        H, K = self.n_heads, self.d_k
        h = self.norm(x_1)
        q, k, v, g_raw = self._split_qkvg(h)
        q = F.normalize(q.view(B, H, K).float(), dim=-1, eps=1e-5)
        k = F.normalize(k.view(B, H, K).float(), dim=-1, eps=1e-5)
        v = v.view(B, H, K).float()
        g = torch.sigmoid(g_raw[:, 0, :]).float().unsqueeze(-1)
        a = 0.72 + 0.265 * torch.sigmoid(self.decay_logit.float())
        v_scale = torch.sqrt((1.0 - a).clamp(min=1e-4)).view(1, H, 1)
        v_eff = v * g * v_scale
        S_new = a.view(1, H, 1, 1) * S + k.unsqueeze(-1) * v_eff.unsqueeze(-2)
        y = (q.unsqueeze(-1) * S_new).sum(dim=-2)
        return self.w_out(y.to(h.dtype).reshape(B, 1, self.inner)), S_new


class FusedCA3Attention(nn.Module):
    """Causal RoPE GQA with static-shape index_copy_ decode for torch.compile / graphs."""

    def __init__(self, d_model: int, n_heads: int, kv_heads: int, max_seq: int, eps: float = 1e-6):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % kv_heads == 0
        self.n_heads = n_heads
        self.kv_heads = kv_heads
        self.head_dim = d_model // n_heads
        self.norm = RMSNorm(d_model, eps=eps)
        kv_dim = kv_heads * self.head_dim
        self.qkv = nn.Linear(d_model, d_model + 2 * kv_dim, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_seq).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos().view(1, 1, max_seq, -1), persistent=False)
        self.register_buffer("sin_cached", freqs.sin().view(1, 1, max_seq, -1), persistent=False)

    def forward(self, x: torch.Tensor, zero_ca3: bool = False) -> torch.Tensor:
        if zero_ca3:
            return torch.zeros_like(x)
        B, T, D = x.shape
        h = self.norm(x)
        kv_dim = self.kv_heads * self.head_dim
        q, k, v = self.qkv(h).split([D, kv_dim, kv_dim], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        cos = self.cos_cached[:, :, :T, :].to(q.dtype)
        sin = self.sin_cached[:, :, :T, :].to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=(self.kv_heads != self.n_heads)
        )
        return self.out(y.transpose(1, 2).contiguous().view(B, T, D))

    def prefill(
        self, x: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, zero_ca3: bool = False
    ) -> torch.Tensor:
        if zero_ca3:
            return torch.zeros_like(x)
        B, T, D = x.shape
        h = self.norm(x)
        kv_dim = self.kv_heads * self.head_dim
        q, k, v = self.qkv(h).split([D, kv_dim, kv_dim], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        cos = self.cos_cached[:, :, :T, :].to(q.dtype)
        sin = self.sin_cached[:, :, :T, :].to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        k_buf[:, :, :T, :] = k.to(k_buf.dtype)
        v_buf[:, :, :T, :] = v.to(v_buf.dtype)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=(self.kv_heads != self.n_heads)
        )
        return self.out(y.transpose(1, 2).contiguous().view(B, T, D))

    def step(
        self,
        x_1: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos_t: torch.Tensor,
        attn_mask: torch.Tensor,
        zero_ca3: bool = False,
    ) -> torch.Tensor:
        if zero_ca3:
            return torch.zeros_like(x_1)
        B, _, D = x_1.shape
        h = self.norm(x_1)
        kv_dim = self.kv_heads * self.head_dim
        q, k, v = self.qkv(h).split([D, kv_dim, kv_dim], dim=-1)
        q = q.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        cos = self.cos_cached.index_select(2, pos_t).to(q.dtype)
        sin = self.sin_cached.index_select(2, pos_t).to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        k_buf.index_copy_(2, pos_t, k.to(k_buf.dtype))
        v_buf.index_copy_(2, pos_t, v.to(v_buf.dtype))
        y = F.scaled_dot_product_attention(
            q,
            k_buf,
            v_buf,
            attn_mask=attn_mask,
            is_causal=False,
            enable_gqa=(self.kv_heads != self.n_heads),
        )
        return self.out(y.transpose(1, 2).contiguous().view(B, 1, D))


class DaatGistGate(nn.Module):
    """Hidden 11th node Da'at: unified O(1) causal Gist Memory + JEPA latent bottleneck."""

    def __init__(self, d_model: int, rank: int, eps: float = 1e-6):
        super().__init__()
        self.rank = rank
        self.norm = RMSNorm(d_model, eps=eps)
        self.w_down = nn.Linear(d_model, rank, bias=False)
        self.scan = DualExpScan(rank)
        self.w_up = nn.Linear(rank, d_model, bias=False)
        self.gist_gain = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor, zero_daat: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        if zero_daat:
            z_lat = torch.zeros(x.size(0), x.size(1), self.rank, device=x.device, dtype=x.dtype)
            return torch.zeros_like(x), z_lat
        z = F.silu(self.w_down(self.norm(x)))
        _, hs = self.scan(z)
        gist = self.w_up(hs) * self.gist_gain.to(x.dtype)
        return gist, hs

    def prefill(
        self, x: torch.Tensor, zero_daat: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.size(0)
        if zero_daat:
            z0 = torch.zeros(B, self.rank, device=x.device, dtype=torch.float32)
            z_lat = torch.zeros(B, x.size(1), self.rank, device=x.device, dtype=x.dtype)
            return torch.zeros_like(x), z_lat, z0, z0
        z = F.silu(self.w_down(self.norm(x)))
        hf, hs = self.scan(z)
        gist = self.w_up(hs) * self.gist_gain.to(x.dtype)
        return gist, hs, hf[:, -1, :].float(), hs[:, -1, :].float()

    def step(
        self,
        x_1: torch.Tensor,
        hf: torch.Tensor,
        hs: torch.Tensor,
        zero_daat: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if zero_daat:
            return torch.zeros_like(x_1), hf, hs
        z = F.silu(self.w_down(self.norm(x_1)))
        _, hs_1, hf_n, hs_n = self.scan.step(z, hf, hs)
        gist = self.w_up(hs_1) * self.gist_gain.to(x_1.dtype)
        return gist, hf_n, hs_n


class RightPillarNode(nn.Module):
    """Right Pillar (Expansion): Fused O(1) STP + optional DualExpScan + FusedSwiGLU."""

    def __init__(self, cfg: Echo2Config, use_scan: bool = True):
        super().__init__()
        self.use_scan = use_scan
        self.stp = FusedSTPMemory(cfg.d_model, n_heads=cfg.stp_heads, d_k=cfg.stp_dk, eps=cfg.norm_eps)
        if use_scan:
            self.norm_s = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.scan = DualExpScan(cfg.d_model)
            self.scan_mix = nn.Parameter(torch.tensor(0.5))
        else:
            self.norm_s = None
            self.scan = None
            self.scan_mix = None
        self.ffn = FusedSwiGLU(cfg.d_model, cfg.ffn_hidden, eps=cfg.norm_eps)

    def forward(self, x: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        x = x + self.stp(x, zero_stp=zero_stp)
        if self.use_scan and self.scan is not None and self.norm_s is not None and self.scan_mix is not None:
            hf, hs = self.scan(self.norm_s(x))
            m = torch.sigmoid(self.scan_mix).to(x.dtype)
            x = x + (m * hf + (1.0 - m) * hs)
        return x + self.ffn(x)

    def prefill(
        self, x: torch.Tensor, zero_stp: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        stp_out, s_final = self.stp.prefill(x, zero_stp=zero_stp)
        x = x + stp_out
        hf_f: Optional[torch.Tensor] = None
        hs_f: Optional[torch.Tensor] = None
        if self.use_scan and self.scan is not None and self.norm_s is not None and self.scan_mix is not None:
            hf, hs = self.scan(self.norm_s(x))
            m = torch.sigmoid(self.scan_mix).to(x.dtype)
            x = x + (m * hf + (1.0 - m) * hs)
            hf_f = hf[:, -1, :].float()
            hs_f = hs[:, -1, :].float()
        return x + self.ffn(x), s_final, hf_f, hs_f

    def step(
        self,
        x_1: torch.Tensor,
        S: torch.Tensor,
        hf: Optional[torch.Tensor],
        hs: Optional[torch.Tensor],
        zero_stp: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        stp_out, s_new = self.stp.step(x_1, S, zero_stp=zero_stp)
        x_1 = x_1 + stp_out
        hf_n: Optional[torch.Tensor] = None
        hs_n: Optional[torch.Tensor] = None
        if self.use_scan and self.scan is not None and self.norm_s is not None and self.scan_mix is not None:
            assert hf is not None and hs is not None
            hf_1, hs_1, hf_n, hs_n = self.scan.step(self.norm_s(x_1), hf, hs)
            m = torch.sigmoid(self.scan_mix).to(x_1.dtype)
            x_1 = x_1 + (m * hf_1 + (1.0 - m) * hs_1)
        return x_1 + self.ffn(x_1), s_new, hf_n, hs_n


class LeftPillarNode(nn.Module):
    """Left Pillar (Constraint / Exact): Fused CA3 GQA + FusedSwiGLU."""

    def __init__(self, cfg: Echo2Config):
        super().__init__()
        self.attn = FusedCA3Attention(
            cfg.d_model, cfg.n_heads_ca3, cfg.kv_heads_ca3, cfg.max_seq_len, eps=cfg.norm_eps
        )
        self.ffn = FusedSwiGLU(cfg.d_model, cfg.ffn_hidden, eps=cfg.norm_eps)

    def forward(self, x: torch.Tensor, zero_ca3: bool = False) -> torch.Tensor:
        x = x + self.attn(x, zero_ca3=zero_ca3)
        return x + self.ffn(x)

    def prefill(
        self, x: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, zero_ca3: bool = False
    ) -> torch.Tensor:
        x = x + self.attn.prefill(x, k_buf, v_buf, zero_ca3=zero_ca3)
        return x + self.ffn(x)

    def step(
        self,
        x_1: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos_t: torch.Tensor,
        attn_mask: torch.Tensor,
        zero_ca3: bool = False,
    ) -> torch.Tensor:
        x_1 = x_1 + self.attn.step(x_1, k_buf, v_buf, pos_t, attn_mask, zero_ca3=zero_ca3)
        return x_1 + self.ffn(x_1)


class TreePathRouter(nn.Module):
    """Lightweight learned softmax router over a node's legal incoming Tree-of-Life paths."""

    def __init__(self, edge_names: Tuple[str, ...], d_model: int, init_logits: Optional[List[float]] = None):
        super().__init__()
        self.edge_names = edge_names
        if init_logits is None:
            logits = torch.zeros(len(edge_names))
        else:
            logits = torch.tensor(init_logits, dtype=torch.float32)
        self.logits = nn.Parameter(logits)
        self.scale = nn.Parameter(torch.ones(1))
        self.eps = 1e-6

    def forward(self, states: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        assert len(states) == len(self.edge_names)
        w = torch.softmax(self.logits.float(), dim=0).to(states[0].dtype)
        out = w[0] * states[0]
        for i in range(1, len(states)):
            out = out + w[i] * states[i]
        return out * self.scale.to(states[0].dtype)

    def weights_dict(self) -> Dict[str, float]:
        w = torch.softmax(self.logits.float(), dim=0).detach().cpu().tolist()
        return {name: round(float(val), 4) for name, val in zip(self.edge_names, w)}


class CrossPillarExchange(nn.Module):
    """Per-channel gated symmetric horizontal path with RMS-normalized delta (zero extra GEMMs)."""

    def __init__(self, name: str, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.name = name
        self.norm_r = RMSNorm(d_model, eps=eps)
        self.norm_l = RMSNorm(d_model, eps=eps)
        self.gate_logit = nn.Parameter(torch.full((d_model,), -0.4))  # ~0.40 init

    def forward(self, right: torch.Tensor, left: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.gate_logit.float()).to(right.dtype)
        r_out = right + g * self.norm_l(left - right)
        l_out = left + g * self.norm_r(right - left)
        return r_out, l_out

    def weight(self) -> float:
        return round(float(torch.sigmoid(self.gate_logit.float()).mean().item()), 4)


@dataclass
class Echo2Cache:
    daat_hf: torch.Tensor
    daat_hs: torch.Tensor
    stp_S: Dict[Tuple[str, int], torch.Tensor]
    scan_hf: Dict[str, torch.Tensor]
    scan_hs: Dict[str, torch.Tensor]
    ca3_k: Dict[Tuple[str, int], torch.Tensor]
    ca3_v: Dict[Tuple[str, int], torch.Tensor]
    max_cache_len: int
    pos: int = 0


class Echo2ForCausalLM(nn.Module):
    """Echo-2 (Etz Chaim): 10 Sephirot + Da'at + 22 learned paths."""

    def __init__(self, config: Echo2Config):
        super().__init__()
        self.config = config
        self.factorized = False
        d = config.d_model
        eps = config.norm_eps

        self.emb = nn.Embedding(config.vocab_size, d)

        # Tier 0: Keter
        self.keter_ffn = FusedSwiGLU(d, config.ffn_hidden, eps=eps)

        # Hidden 11th node: Da'at (Gist Memory + JEPA latent)
        self.daat = DaatGistGate(d, config.daat_rank, eps=eps)

        # Tier 1: Chokhmah (Right) || Binah (Left)
        self.chokhmah = RightPillarNode(config, use_scan=True)
        self.binah = LeftPillarNode(config)
        self.path_chokhmah_binah = CrossPillarExchange("chokhmah<->binah", d)

        # Tier 2 (Recurrent Heart): Chesed (Right) || Gevurah (Left) -> Tiferet
        self.chesed = RightPillarNode(config, use_scan=False)
        self.gevurah = LeftPillarNode(config)
        self.path_chesed_gevurah = CrossPillarExchange("chesed<->gevurah", d)
        self.tiferet_bridge = FastKANRecurrenceBridge(
            d,
            bottleneck_rank=config.bridge_rank,
            grid_size=config.bridge_grid,
            num_loop_passes=max(2, config.loop_passes),
        )
        self.tiferet_ffn = FusedSwiGLU(d, config.ffn_core, eps=eps)

        # Tier 3: Netzach (Right) || Hod (Left)
        self.netzach = RightPillarNode(config, use_scan=True)
        self.hod = LeftPillarNode(config)
        self.path_netzach_hod = CrossPillarExchange("netzach<->hod", d)

        # Tier 4: Yesod (CA3 Consolidation) -> Malkuth
        self.yesod = LeftPillarNode(config)
        self.norm_f = RMSNorm(d, eps=eps)

        if not config.tied_embeddings:
            self.lm_head: Optional[nn.Linear] = nn.Linear(d, config.vocab_size, bias=False)
        else:
            self.lm_head = None

        # Learned Tree-of-Life Path Routers (all 22 classic paths accounted for)
        self.router_chesed_in = TreePathRouter(("chokhmah->chesed",), d)
        self.router_gevurah_in = TreePathRouter(("binah->gevurah",), d)
        self.router_tiferet = TreePathRouter(
            (
                "keter->tiferet",
                "chokhmah->tiferet",
                "binah->tiferet",
                "chesed->tiferet",
                "gevurah->tiferet",
            ),
            d,
            init_logits=[-1.0, -0.5, -0.5, 0.5, 0.5],
        )
        self.router_netzach = TreePathRouter(("chesed->netzach", "tiferet->netzach"), d, init_logits=[0.0, 0.5])
        self.router_hod = TreePathRouter(("gevurah->hod", "tiferet->hod"), d, init_logits=[0.0, 0.5])
        self.router_yesod = TreePathRouter(("tiferet->yesod", "netzach->yesod", "hod->yesod"), d)
        self.router_malkuth = TreePathRouter(
            ("yesod->malkuth", "netzach->malkuth", "hod->malkuth"),
            d,
            init_logits=[2.0, -0.5, -0.5],
        )
        # Direct Keter -> Chokhmah / Binah scalar gains (2 of the 22 paths)
        self.keter_to_chokhmah_gain = nn.Parameter(torch.ones(1))
        self.keter_to_binah_gain = nn.Parameter(torch.ones(1))
        # Da'at injection into Tier 1, Tiferet (Tier 2), and Yesod
        self.daat_t1_gain = nn.Parameter(torch.tensor(0.5))
        self.daat_t2_gain = nn.Parameter(torch.tensor(0.25))
        self.daat_tiferet_gain = nn.Parameter(torch.tensor(0.25))
        # Feedback strength when looping back into Chesed/Gevurah on pass p > 0
        self.feedback_gain = nn.Parameter(torch.tensor(0.5))

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        scale = 1.0 / math.sqrt(2.0 * 6.0)
        for name, p in self.named_parameters():
            if name.endswith(("w_down.weight", "w_out.weight", "attn.out.weight")):
                p.data.mul_(scale)

    def _apply_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        sc = self.config.logit_softcap
        if sc and sc > 0.0:
            return torch.tanh(logits / sc) * sc
        return logits

    def _proj_head(self, h: torch.Tensor) -> torch.Tensor:
        w = self.emb.weight if self.lm_head is None else self.lm_head.weight
        return self._apply_softcap(F.linear(h, w.to(h.dtype)))

    def path_weights_dict(self) -> Dict[str, float]:
        """Return learned effective weights for all 22 Tree-of-Life paths."""
        out: Dict[str, float] = {
            "keter->chokhmah": round(float(self.keter_to_chokhmah_gain.item()), 4),
            "keter->binah": round(float(self.keter_to_binah_gain.item()), 4),
            "chokhmah<->binah": self.path_chokhmah_binah.weight(),
            "chesed<->gevurah": self.path_chesed_gevurah.weight(),
            "netzach<->hod": self.path_netzach_hod.weight(),
        }
        for r in (
            self.router_chesed_in,
            self.router_gevurah_in,
            self.router_tiferet,
            self.router_netzach,
            self.router_hod,
            self.router_yesod,
            self.router_malkuth,
        ):
            out.update(r.weights_dict())
        return out

    def count_params(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        vocab = self.emb.weight.numel() + (self.lm_head.weight.numel() if self.lm_head is not None else 0)
        return {"total": total, "vocab": vocab, "body": total - vocab}

    def _ca3_slots(self) -> List[Tuple[str, int]]:
        slots: List[Tuple[str, int]] = [("binah", 0), ("hod", 0), ("yesod", 0)]
        for p in range(self.config.loop_passes):
            slots.append(("gevurah", p))
        return slots

    def _stp_slots(self) -> List[Tuple[str, int]]:
        slots: List[Tuple[str, int]] = [("chokhmah", 0), ("netzach", 0)]
        for p in range(self.config.loop_passes):
            slots.append(("chesed", p))
        return slots

    def kv_cache_bytes_per_tok_bf16(self) -> int:
        cfg = self.config
        head_dim = cfg.d_model // cfg.n_heads_ca3
        return len(self._ca3_slots()) * 2 * cfg.kv_heads_ca3 * head_dim * 2

    def stp_state_fixed_bytes_fp32(self) -> int:
        cfg = self.config
        return len(self._stp_slots()) * cfg.stp_heads * cfg.stp_dk * cfg.stp_dk * 4

    def _maybe_ckpt(self, fn, *args, ckpt: bool):
        if ckpt and self.training and torch.is_grad_enabled():
            return torch_checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward_hidden(
        self,
        ids: torch.Tensor,
        *,
        zero_stp: bool = False,
        zero_ca3: bool = False,
        zero_daat: bool = False,
        return_pass_hiddens: bool = False,
        return_daat_latent: bool = False,
        checkpoint_mode: str = "none",
    ):
        ckpt = checkpoint_mode == "block"
        x = self.emb(ids)
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))

        # Tier 0: Keter
        keter = x + self._maybe_ckpt(self.keter_ffn, x, ckpt=ckpt)

        # Da'at (hidden 11th node: O(1) Gist + JEPA latent)
        gist, daat_lat = self.daat(keter, zero_daat=zero_daat)

        # Tier 1: Chokhmah (Right) || Binah (Left)
        dt1 = self.daat_t1_gain.to(keter.dtype) * gist
        c_in = self.keter_to_chokhmah_gain.to(keter.dtype) * keter + dt1
        b_in = self.keter_to_binah_gain.to(keter.dtype) * keter + dt1
        chokhmah = self._maybe_ckpt(lambda t: self.chokhmah(t, zero_stp=zero_stp), c_in, ckpt=ckpt)
        binah = self._maybe_ckpt(lambda t: self.binah(t, zero_ca3=zero_ca3), b_in, ckpt=ckpt)
        chokhmah, binah = self.path_chokhmah_binah(chokhmah, binah)

        # Tier 2: Recurrent Heart (Chesed || Gevurah -> Tiferet)
        dt2 = self.daat_t2_gain.to(keter.dtype) * gist
        chesed_base = self.router_chesed_in((chokhmah,)) + dt2
        gevurah_base = self.router_gevurah_in((binah,)) + dt2
        tiferet: Optional[torch.Tensor] = None
        pass_hiddens: List[torch.Tensor] = []
        fb_g = self.feedback_gain.to(keter.dtype)

        for p in range(self.config.loop_passes):
            if p == 0 or tiferet is None:
                ch_in, gv_in = chesed_base, gevurah_base
            else:
                fb = self.tiferet_bridge(tiferet, pass_idx=p - 1)
                ch_in = chesed_base + fb_g * fb
                gv_in = gevurah_base + fb_g * fb
            chesed = self._maybe_ckpt(lambda t: self.chesed(t, zero_stp=zero_stp), ch_in, ckpt=ckpt)
            gevurah = self._maybe_ckpt(lambda t: self.gevurah(t, zero_ca3=zero_ca3), gv_in, ckpt=ckpt)
            chesed, gevurah = self.path_chesed_gevurah(chesed, gevurah)
            tif_in = self.router_tiferet((keter, chokhmah, binah, chesed, gevurah)) + self.daat_tiferet_gain.to(keter.dtype) * gist
            tiferet = tif_in + self._maybe_ckpt(self.tiferet_ffn, tif_in, ckpt=ckpt)
            if return_pass_hiddens:
                pass_hiddens.append(tiferet)

        assert tiferet is not None

        # Tier 3: Netzach (Right) || Hod (Left)
        n_in = self.router_netzach((chesed, tiferet))
        h_in = self.router_hod((gevurah, tiferet))
        netzach = self._maybe_ckpt(lambda t: self.netzach(t, zero_stp=zero_stp), n_in, ckpt=ckpt)
        hod = self._maybe_ckpt(lambda t: self.hod(t, zero_ca3=zero_ca3), h_in, ckpt=ckpt)
        netzach, hod = self.path_netzach_hod(netzach, hod)

        # Tier 4: Yesod (CA3 Consolidation) -> Malkuth
        y_in = self.router_yesod((tiferet, netzach, hod)) + dt2
        yesod = self._maybe_ckpt(lambda t: self.yesod(t, zero_ca3=zero_ca3), y_in, ckpt=ckpt)
        malkuth = self.router_malkuth((yesod, netzach, hod))
        h = self.norm_f(malkuth)

        if return_pass_hiddens and return_daat_latent:
            return h, pass_hiddens, daat_lat
        if return_pass_hiddens:
            return h, pass_hiddens
        if return_daat_latent:
            return h, daat_lat
        return h

    def forward(self, ids: torch.Tensor, **kwargs) -> torch.Tensor:
        return self._proj_head(self.forward_hidden(ids, **kwargs))

    def _ce_chunk(self, h_c: torch.Tensor, y_c: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        logits_c = self._apply_softcap(F.linear(h_c, w)).float()
        return F.cross_entropy(logits_c, y_c, reduction="sum")

    def _chunked_ce(self, h_flat: torch.Tensor, y_flat: torch.Tensor) -> torch.Tensor:
        n = h_flat.size(0)
        chunk = max(128, int(self.config.ce_chunk_toks))
        w = (self.emb.weight if self.lm_head is None else self.lm_head.weight).to(h_flat.dtype)
        use_ckpt = self.training and torch.is_grad_enabled() and h_flat.requires_grad
        tot = h_flat.new_zeros((), dtype=torch.float32)
        for i in range(0, n, chunk):
            hc = h_flat[i : i + chunk]
            yc = y_flat[i : i + chunk]
            if use_ckpt:
                tot = tot + torch_checkpoint(self._ce_chunk, hc, yc, w, use_reentrant=False)
            else:
                tot = tot + self._ce_chunk(hc, yc, w)
        return tot / float(n)

    def chunked_loss(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor,
        zero_stp: bool = False,
        zero_ca3: bool = False,
        zero_daat: bool = False,
        checkpoint_mode: str = "none",
    ) -> torch.Tensor:
        h = self.forward_hidden(
            ids, zero_stp=zero_stp, zero_ca3=zero_ca3, zero_daat=zero_daat, checkpoint_mode=checkpoint_mode
        )
        return self._chunked_ce(h.reshape(-1, self.config.d_model), targets.reshape(-1))

    def chunked_multipass_loss(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        pass_weights: Tuple[float, ...] = (0.15, 0.85),
        aux_subsample: float = 0.125,
        checkpoint_mode: str = "none",
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        h_final, pass_hs, daat_lat = self.forward_hidden(
            ids,
            return_pass_hiddens=True,
            return_daat_latent=True,
            checkpoint_mode=checkpoint_mode,
        )
        d = self.config.d_model
        y_flat = targets.reshape(-1)
        final_ce = self._chunked_ce(h_final.reshape(-1, d), y_flat)

        n_p = len(pass_hs)
        if n_p >= 2:
            aux_w = float(pass_weights[0])
            fin_w = float(pass_weights[-1])
            step = max(1, int(round(1.0 / max(aux_subsample, 0.01))))
            p0_flat = self.norm_f(pass_hs[0].reshape(-1, d)[::step])
            aux_ce = self._chunked_ce(p0_flat, y_flat[::step])
            total = fin_w * final_ce + aux_w * aux_ce
            info = {"p1_ce": float(aux_ce.detach().item()), "p2_ce": float(final_ce.detach().item())}
        else:
            total = final_ce
            info = {"p1_ce": float(final_ce.detach().item()), "p2_ce": float(final_ce.detach().item())}
        return total, info, h_final, daat_lat

    def init_cache(
        self,
        batch_size: int = 1,
        max_cache_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Echo2Cache:
        cfg = self.config
        if device is None:
            device = self.emb.weight.device
        if dtype is None:
            dtype = self.emb.weight.dtype
        clen = int(max_cache_len) if max_cache_len is not None else cfg.max_seq_len
        clen = min(clen, cfg.max_seq_len)
        head_dim = cfg.d_model // cfg.n_heads_ca3
        daat_hf = torch.zeros(batch_size, cfg.daat_rank, device=device, dtype=torch.float32)
        daat_hs = torch.zeros(batch_size, cfg.daat_rank, device=device, dtype=torch.float32)
        stp_S = {
            slot: torch.zeros(batch_size, cfg.stp_heads, cfg.stp_dk, cfg.stp_dk, device=device, dtype=torch.float32)
            for slot in self._stp_slots()
        }
        scan_hf = {
            name: torch.zeros(batch_size, cfg.d_model, device=device, dtype=torch.float32)
            for name in ("chokhmah", "netzach")
        }
        scan_hs = {
            name: torch.zeros(batch_size, cfg.d_model, device=device, dtype=torch.float32)
            for name in ("chokhmah", "netzach")
        }
        ca3_k = {
            slot: torch.zeros(batch_size, cfg.kv_heads_ca3, clen, head_dim, device=device, dtype=dtype)
            for slot in self._ca3_slots()
        }
        ca3_v = {
            slot: torch.zeros(batch_size, cfg.kv_heads_ca3, clen, head_dim, device=device, dtype=dtype)
            for slot in self._ca3_slots()
        }
        return Echo2Cache(
            daat_hf=daat_hf,
            daat_hs=daat_hs,
            stp_S=stp_S,
            scan_hf=scan_hf,
            scan_hs=scan_hs,
            ca3_k=ca3_k,
            ca3_v=ca3_v,
            max_cache_len=clen,
            pos=0,
        )

    def prefill_cache(
        self,
        tok_ids: torch.Tensor,
        cache: Echo2Cache,
        *,
        zero_stp: bool = False,
        zero_ca3: bool = False,
        zero_daat: bool = False,
    ) -> torch.Tensor:
        T = tok_ids.size(1)
        assert cache.pos == 0, f"prefill_cache requires empty cache (pos=0), got {cache.pos}"
        assert T <= cache.max_cache_len, f"prompt {T} > cache len {cache.max_cache_len}"

        x = self.emb(tok_ids)
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))

        keter = x + self.keter_ffn(x)
        gist, _, dhf, dhs = self.daat.prefill(keter, zero_daat=zero_daat)
        cache.daat_hf = dhf
        cache.daat_hs = dhs

        dt1 = self.daat_t1_gain.to(keter.dtype) * gist
        c_in = self.keter_to_chokhmah_gain.to(keter.dtype) * keter + dt1
        b_in = self.keter_to_binah_gain.to(keter.dtype) * keter + dt1
        chokhmah, s_ck, hf_ck, hs_ck = self.chokhmah.prefill(c_in, zero_stp=zero_stp)
        cache.stp_S[("chokhmah", 0)] = s_ck
        if hf_ck is not None and hs_ck is not None:
            cache.scan_hf["chokhmah"] = hf_ck
            cache.scan_hs["chokhmah"] = hs_ck
        binah = self.binah.prefill(
            b_in, cache.ca3_k[("binah", 0)], cache.ca3_v[("binah", 0)], zero_ca3=zero_ca3
        )
        chokhmah, binah = self.path_chokhmah_binah(chokhmah, binah)

        dt2 = self.daat_t2_gain.to(keter.dtype) * gist
        chesed_base = self.router_chesed_in((chokhmah,)) + dt2
        gevurah_base = self.router_gevurah_in((binah,)) + dt2
        tiferet: Optional[torch.Tensor] = None
        fb_g = self.feedback_gain.to(keter.dtype)
        for p in range(self.config.loop_passes):
            if p == 0 or tiferet is None:
                ch_in, gv_in = chesed_base, gevurah_base
            else:
                fb = self.tiferet_bridge(tiferet, pass_idx=p - 1)
                ch_in = chesed_base + fb_g * fb
                gv_in = gevurah_base + fb_g * fb
            chesed, s_ch, _, _ = self.chesed.prefill(ch_in, zero_stp=zero_stp)
            cache.stp_S[("chesed", p)] = s_ch
            gevurah = self.gevurah.prefill(
                gv_in, cache.ca3_k[("gevurah", p)], cache.ca3_v[("gevurah", p)], zero_ca3=zero_ca3
            )
            chesed, gevurah = self.path_chesed_gevurah(chesed, gevurah)
            tif_in = self.router_tiferet((keter, chokhmah, binah, chesed, gevurah)) + self.daat_tiferet_gain.to(keter.dtype) * gist
            tiferet = tif_in + self.tiferet_ffn(tif_in)
        assert tiferet is not None

        n_in = self.router_netzach((chesed, tiferet))
        h_in = self.router_hod((gevurah, tiferet))
        netzach, s_nz, hf_nz, hs_nz = self.netzach.prefill(n_in, zero_stp=zero_stp)
        cache.stp_S[("netzach", 0)] = s_nz
        if hf_nz is not None and hs_nz is not None:
            cache.scan_hf["netzach"] = hf_nz
            cache.scan_hs["netzach"] = hs_nz
        hod = self.hod.prefill(h_in, cache.ca3_k[("hod", 0)], cache.ca3_v[("hod", 0)], zero_ca3=zero_ca3)
        netzach, hod = self.path_netzach_hod(netzach, hod)

        y_in = self.router_yesod((tiferet, netzach, hod)) + dt2
        yesod = self.yesod.prefill(y_in, cache.ca3_k[("yesod", 0)], cache.ca3_v[("yesod", 0)], zero_ca3=zero_ca3)
        malkuth = self.router_malkuth((yesod, netzach, hod))
        cache.pos = T
        return self._proj_head(self.norm_f(malkuth[:, -1:, :]))

    def forward_step_static(
        self,
        tok_ids_1: torch.Tensor,
        pos_t: torch.Tensor,
        attn_mask: torch.Tensor,
        daat_hf: torch.Tensor,
        daat_hs: torch.Tensor,
        stp_states: List[torch.Tensor],
        scan_hfs: List[torch.Tensor],
        scan_hss: List[torch.Tensor],
        ca3_ks: List[torch.Tensor],
        ca3_vs: List[torch.Tensor],
        *,
        zero_stp: bool = False,
        zero_ca3: bool = False,
        zero_daat: bool = False,
    ):
        """Pure static-shape single-token step designed for torch.compile / HIP-CUDA Graphs."""
        x = self.emb(tok_ids_1)
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))

        keter = x + self.keter_ffn(x)
        gist, dhf_n, dhs_n = self.daat.step(keter, daat_hf, daat_hs, zero_daat=zero_daat)

        dt1 = self.daat_t1_gain.to(keter.dtype) * gist
        c_in = self.keter_to_chokhmah_gain.to(keter.dtype) * keter + dt1
        b_in = self.keter_to_binah_gain.to(keter.dtype) * keter + dt1

        chokhmah, s_ck, hf_ck, hs_ck = self.chokhmah.step(
            c_in, stp_states[0], scan_hfs[0], scan_hss[0], zero_stp=zero_stp
        )
        binah = self.binah.step(b_in, ca3_ks[0], ca3_vs[0], pos_t, attn_mask, zero_ca3=zero_ca3)
        chokhmah, binah = self.path_chokhmah_binah(chokhmah, binah)

        dt2 = self.daat_t2_gain.to(keter.dtype) * gist
        chesed_base = self.router_chesed_in((chokhmah,)) + dt2
        gevurah_base = self.router_gevurah_in((binah,)) + dt2
        tiferet: Optional[torch.Tensor] = None
        fb_g = self.feedback_gain.to(keter.dtype)
        new_chesed_S: List[torch.Tensor] = []

        for p in range(self.config.loop_passes):
            if p == 0 or tiferet is None:
                ch_in, gv_in = chesed_base, gevurah_base
            else:
                fb = self.tiferet_bridge(tiferet, pass_idx=p - 1)
                ch_in = chesed_base + fb_g * fb
                gv_in = gevurah_base + fb_g * fb
            chesed, s_ch, _, _ = self.chesed.step(
                ch_in, stp_states[2 + p], None, None, zero_stp=zero_stp
            )
            new_chesed_S.append(s_ch)
            gevurah = self.gevurah.step(
                gv_in, ca3_ks[3 + p], ca3_vs[3 + p], pos_t, attn_mask, zero_ca3=zero_ca3
            )
            chesed, gevurah = self.path_chesed_gevurah(chesed, gevurah)
            tif_in = self.router_tiferet((keter, chokhmah, binah, chesed, gevurah)) + self.daat_tiferet_gain.to(keter.dtype) * gist
            tiferet = tif_in + self.tiferet_ffn(tif_in)
        assert tiferet is not None

        n_in = self.router_netzach((chesed, tiferet))
        h_in = self.router_hod((gevurah, tiferet))
        netzach, s_nz, hf_nz, hs_nz = self.netzach.step(
            n_in, stp_states[1], scan_hfs[1], scan_hss[1], zero_stp=zero_stp
        )
        hod = self.hod.step(h_in, ca3_ks[1], ca3_vs[1], pos_t, attn_mask, zero_ca3=zero_ca3)
        netzach, hod = self.path_netzach_hod(netzach, hod)

        y_in = self.router_yesod((tiferet, netzach, hod)) + dt2
        yesod = self.yesod.step(y_in, ca3_ks[2], ca3_vs[2], pos_t, attn_mask, zero_ca3=zero_ca3)
        malkuth = self.router_malkuth((yesod, netzach, hod))
        logits = self._proj_head(self.norm_f(malkuth))
        return logits, dhf_n, dhs_n, [s_ck, s_nz, *new_chesed_S], [hf_ck, hf_nz], [hs_ck, hs_nz]

    def forward_step(
        self,
        tok_ids_1: torch.Tensor,
        cache: Echo2Cache,
        *,
        zero_stp: bool = False,
        zero_ca3: bool = False,
        zero_daat: bool = False,
    ) -> torch.Tensor:
        device = tok_ids_1.device
        pos_t = torch.tensor([cache.pos], device=device, dtype=torch.long)
        attn_mask = (torch.arange(cache.max_cache_len, device=device) <= cache.pos).view(
            1, 1, 1, cache.max_cache_len
        )
        stp_slots = self._stp_slots()
        ca3_slots = self._ca3_slots()
        logits, dhf_n, dhs_n, new_S, new_hf, new_hs = self.forward_step_static(
            tok_ids_1,
            pos_t,
            attn_mask,
            cache.daat_hf,
            cache.daat_hs,
            [cache.stp_S[s] for s in stp_slots],
            [cache.scan_hf["chokhmah"], cache.scan_hf["netzach"]],
            [cache.scan_hs["chokhmah"], cache.scan_hs["netzach"]],
            [cache.ca3_k[s] for s in ca3_slots],
            [cache.ca3_v[s] for s in ca3_slots],
            zero_stp=zero_stp,
            zero_ca3=zero_ca3,
            zero_daat=zero_daat,
        )
        cache.daat_hf = dhf_n
        cache.daat_hs = dhs_n
        for slot, val in zip(stp_slots, new_S):
            cache.stp_S[slot] = val
        cache.scan_hf["chokhmah"], cache.scan_hf["netzach"] = new_hf[0], new_hf[1]
        cache.scan_hs["chokhmah"], cache.scan_hs["netzach"] = new_hs[0], new_hs[1]
        cache.pos += 1
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = 0,
        zero_stp: bool = False,
        zero_ca3: bool = False,
        zero_daat: bool = False,
    ) -> torch.Tensor:
        self.eval()
        ids = input_ids.clone()
        clen = min(self.config.max_seq_len, ids.size(1) + max_new_tokens + 1)
        cache = self.init_cache(ids.size(0), max_cache_len=clen, device=ids.device, dtype=self.emb.weight.dtype)
        logits = self.prefill_cache(ids, cache, zero_stp=zero_stp, zero_ca3=zero_ca3, zero_daat=zero_daat)[:, -1, :].float()
        for step_i in range(max_new_tokens):
            if step_i > 0:
                logits = self.forward_step(ids[:, -1:], cache, zero_stp=zero_stp, zero_ca3=zero_ca3, zero_daat=zero_daat)[:, -1, :].float()
            if temperature <= 1e-5:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, nxt], dim=-1)
            if eos_token_id is not None and ids.size(0) == 1 and int(nxt.item()) == eos_token_id:
                break
        return ids


class Echo2StaticDecoder(nn.Module):
    """Zero-allocation, zero-CPU-sync static-buffer decoder with torch.compile + CUDA/HIP Graph support."""

    def __init__(
        self,
        model: Echo2ForCausalLM,
        batch_size: int = 1,
        max_cache_len: int = 2048,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.model = model
        self.batch_size = int(batch_size)
        self.max_cache_len = min(int(max_cache_len), model.config.max_seq_len)
        dev = device if device is not None else model.emb.weight.device
        dt = dtype if dtype is not None else model.emb.weight.dtype
        self._dev = dev
        self._dtype = dt
        self._stp_slots = model._stp_slots()
        self._ca3_slots = model._ca3_slots()
        self._compiled_step = None
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._mode: str = "eager"

        cfg = model.config
        hd = cfg.d_model // cfg.n_heads_ca3
        self.register_buffer("daat_hf", torch.zeros(self.batch_size, cfg.daat_rank, device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("daat_hs", torch.zeros(self.batch_size, cfg.daat_rank, device=dev, dtype=torch.float32), persistent=False)
        for i in range(len(self._stp_slots)):
            self.register_buffer(
                f"stp_S_{i}",
                torch.zeros(self.batch_size, cfg.stp_heads, cfg.stp_dk, cfg.stp_dk, device=dev, dtype=torch.float32),
                persistent=False,
            )
        for i in range(2):
            self.register_buffer(f"scan_hf_{i}", torch.zeros(self.batch_size, cfg.d_model, device=dev, dtype=torch.float32), persistent=False)
            self.register_buffer(f"scan_hs_{i}", torch.zeros(self.batch_size, cfg.d_model, device=dev, dtype=torch.float32), persistent=False)
        for i in range(len(self._ca3_slots)):
            self.register_buffer(f"ca3_k_{i}", torch.zeros(self.batch_size, cfg.kv_heads_ca3, self.max_cache_len, hd, device=dev, dtype=dt), persistent=False)
            self.register_buffer(f"ca3_v_{i}", torch.zeros(self.batch_size, cfg.kv_heads_ca3, self.max_cache_len, hd, device=dev, dtype=dt), persistent=False)

        self.register_buffer("tok_buf", torch.zeros(self.batch_size, 1, device=dev, dtype=torch.long), persistent=False)
        self.register_buffer("pos_buf", torch.zeros(1, device=dev, dtype=torch.long), persistent=False)
        idx = torch.arange(self.max_cache_len, device=dev)
        self.register_buffer("mask_table", idx.unsqueeze(0) <= idx.unsqueeze(1), persistent=False)  # [clen, clen] bool

    def _step_once(self) -> None:
        attn_mask = self.mask_table.index_select(0, self.pos_buf).view(1, 1, 1, self.max_cache_len)
        stp_in = [getattr(self, f"stp_S_{i}") for i in range(len(self._stp_slots))]
        hf_in = [self.scan_hf_0, self.scan_hf_1]
        hs_in = [self.scan_hs_0, self.scan_hs_1]
        k_in = [getattr(self, f"ca3_k_{i}") for i in range(len(self._ca3_slots))]
        v_in = [getattr(self, f"ca3_v_{i}") for i in range(len(self._ca3_slots))]

        logits, dhf_n, dhs_n, new_S, new_hf, new_hs = self.model.forward_step_static(
            self.tok_buf,
            self.pos_buf,
            attn_mask,
            self.daat_hf,
            self.daat_hs,
            stp_in,
            hf_in,
            hs_in,
            k_in,
            v_in,
        )
        self.daat_hf.copy_(dhf_n)
        self.daat_hs.copy_(dhs_n)
        for i, val in enumerate(new_S):
            getattr(self, f"stp_S_{i}").copy_(val)
        self.scan_hf_0.copy_(new_hf[0])
        self.scan_hf_1.copy_(new_hf[1])
        self.scan_hs_0.copy_(new_hs[0])
        self.scan_hs_1.copy_(new_hs[1])
        nxt = logits[:, -1:, :].float().argmax(dim=-1)
        self.tok_buf.copy_(nxt)
        self.pos_buf.add_(1)

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Prefill static buffers via exact parallel prefill_cache(). Returns first greedy token [B, 1]."""
        assert prompt_ids.size(0) == self.batch_size
        assert prompt_ids.size(1) < self.max_cache_len, (
            f"prompt_len={prompt_ids.size(1)} must be < max_cache_len={self.max_cache_len} to leave decode room"
        )
        cache = self.model.init_cache(
            self.batch_size, max_cache_len=self.max_cache_len, device=self._dev, dtype=self._dtype
        )
        with (torch.amp.autocast("cuda", dtype=torch.bfloat16) if self._dev.type == "cuda" and self._dtype == torch.bfloat16 else torch.no_grad()):
            logits = self.model.prefill_cache(prompt_ids, cache)
        self.daat_hf.copy_(cache.daat_hf)
        self.daat_hs.copy_(cache.daat_hs)
        for i, s in enumerate(self._stp_slots):
            getattr(self, f"stp_S_{i}").copy_(cache.stp_S[s])
        self.scan_hf_0.copy_(cache.scan_hf["chokhmah"])
        self.scan_hf_1.copy_(cache.scan_hf["netzach"])
        self.scan_hs_0.copy_(cache.scan_hs["chokhmah"])
        self.scan_hs_1.copy_(cache.scan_hs["netzach"])
        for i, s in enumerate(self._ca3_slots):
            getattr(self, f"ca3_k_{i}").copy_(cache.ca3_k[s])
            getattr(self, f"ca3_v_{i}").copy_(cache.ca3_v[s])
        nxt = logits[:, -1:, :].float().argmax(dim=-1)
        self.tok_buf.copy_(nxt)
        self.pos_buf.fill_(prompt_ids.size(1))
        return nxt.clone()

    @torch.no_grad()
    def compile(self, use_cudagraph: bool = True, use_torch_compile: bool = True) -> str:
        """Prepare fastest single-token decode engine; returns active mode string."""
        self.model.eval()
        self._graph = None
        self._compiled_step = None
        if self._dev.type != "cuda":
            self._mode = "eager_cpu"
            return self._mode

        step_fn = self._step_once
        if use_torch_compile:
            try:
                step_fn = torch.compile(self._step_once, mode="default", fullgraph=False)
                self._compiled_step = step_fn
            except Exception:
                self._compiled_step = None
                step_fn = self._step_once

        # Warmup on safe dummy position near start of buffer
        saved_pos = self.pos_buf.clone()
        saved_tok = self.tok_buf.clone()
        self.pos_buf.fill_(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if self._dtype == torch.bfloat16 else torch.no_grad():
            for _ in range(3):
                step_fn()
            torch.cuda.synchronize(self._dev)

            if use_cudagraph and getattr(torch.version, "hip", None) is None:
                try:
                    self.pos_buf.fill_(1)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        step_fn()
                    torch.cuda.synchronize(self._dev)
                    self._graph = g
                    self._mode = "compiled+cudagraph" if self._compiled_step is not None else "cudagraph"
                    self.pos_buf.copy_(saved_pos)
                    self.tok_buf.copy_(saved_tok)
                    return self._mode
                except Exception:
                    self._graph = None

        self.pos_buf.copy_(saved_pos)
        self.tok_buf.copy_(saved_tok)
        self._mode = "compiled" if self._compiled_step is not None else "eager"
        return self._mode

    @torch.no_grad()
    def decode(self, n_tokens: int) -> torch.Tensor:
        """Generate n_tokens total (first token already produced by prefill())."""
        out = torch.empty(self.batch_size, n_tokens, device=self._dev, dtype=torch.long)
        if n_tokens <= 0:
            return out
        out[:, 0:1] = self.tok_buf
        step_fn = self._compiled_step if self._compiled_step is not None else self._step_once
        with (torch.amp.autocast("cuda", dtype=torch.bfloat16) if self._dev.type == "cuda" and self._dtype == torch.bfloat16 else torch.no_grad()):
            for i in range(1, n_tokens):
                if self._graph is not None:
                    self._graph.replay()
                else:
                    step_fn()
                out[:, i : i + 1] = self.tok_buf
        return out
