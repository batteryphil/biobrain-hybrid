"""
BioBrain-Hybrid Architecture (3:1 O(1) STP + Dual-Timescale Scan + CA3 Hippocampal Attention).

Preset '50m' matches the released BioBrain-Hybrid-50M-1B checkpoint byte-for-byte
(50,369,304 params, strict=True state_dict compatibility).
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

from .kernels import fused_dual_exp_scan, fused_stp_memory, fused_swiglu
from .loop_bridge import BlockAttnRes, FastKANRecurrenceBridge


@dataclass
class BioHybridConfig:
    vocab_size: int = 49152
    emb_dim: int = 256
    d_model: int = 576
    n_layers: int = 12
    ca3_layers: Tuple[int, ...] = (3, 7, 11)
    n_heads_ca3: int = 9
    kv_heads_ca3: Optional[int] = None  # None -> MHA; int -> GQA
    stp_heads: int = 12
    stp_dk: int = 32
    ffn_bio: int = 1284
    ffn_ca3: int = 1056
    max_seq_len: int = 1024
    tied_embeddings: bool = True
    ce_chunk_toks: int = 2048
    loop_start: int = 0
    loop_end: int = 0
    loop_passes: int = 1
    use_kan_bridge: bool = False
    bridge_rank: int = 256
    bridge_grid: int = 8
    use_attn_res: bool = False
    attn_res_block_size: int = 4
    logit_softcap: float = 0.0

    @classmethod
    def from_preset(cls, name: str) -> "BioHybridConfig":
        key = name.lower().strip()
        if key == "50m":
            return cls()
        if key == "150m":
            return cls(
                vocab_size=49152, emb_dim=768, d_model=768, n_layers=16,
                ca3_layers=(3, 7, 11, 15), n_heads_ca3=12, kv_heads_ca3=None,
                stp_heads=16, stp_dk=32, ffn_bio=1792, ffn_ca3=1536, max_seq_len=2048,
                tied_embeddings=True,
            )
        if key in ("loop_150m", "loop150m"):
            return cls(
                vocab_size=49152, emb_dim=768, d_model=768, n_layers=16,
                ca3_layers=(3, 7, 11, 15), n_heads_ca3=12, kv_heads_ca3=4,
                stp_heads=16, stp_dk=32, ffn_bio=2304, ffn_ca3=2304, max_seq_len=2048,
                tied_embeddings=True,
                loop_start=4, loop_end=12, loop_passes=2,
                use_kan_bridge=True, bridge_rank=192, bridge_grid=8,
                use_attn_res=True, attn_res_block_size=4, logit_softcap=30.0,
            )
        if key in ("loop_300m", "loop300m"):
            return cls(
                vocab_size=49152, emb_dim=1152, d_model=1152, n_layers=16,
                ca3_layers=(3, 7, 11, 15), n_heads_ca3=18, kv_heads_ca3=6,
                stp_heads=24, stp_dk=32, ffn_bio=3200, ffn_ca3=3200, max_seq_len=2048,
                tied_embeddings=True,
                loop_start=4, loop_end=12, loop_passes=3,
                use_kan_bridge=True, bridge_rank=256, bridge_grid=8,
                use_attn_res=True, attn_res_block_size=4, logit_softcap=30.0,
            )
        if key in ("loop_1b", "loop1b"):
            return cls(
                vocab_size=49152, emb_dim=2048, d_model=2048, n_layers=20,
                ca3_layers=(3, 7, 11, 15, 19), n_heads_ca3=16, kv_heads_ca3=4,
                stp_heads=48, stp_dk=32, ffn_bio=5376, ffn_ca3=5376, max_seq_len=4096,
                tied_embeddings=True,
                loop_start=4, loop_end=16, loop_passes=2,
                use_kan_bridge=True, bridge_rank=384, bridge_grid=8,
                use_attn_res=True, attn_res_block_size=4, logit_softcap=30.0,
            )
        if key == "350m":
            return cls(
                vocab_size=49152, emb_dim=1024, d_model=1024, n_layers=24,
                ca3_layers=(3, 7, 11, 15, 19, 23), n_heads_ca3=16, kv_heads_ca3=8,
                stp_heads=24, stp_dk=32, ffn_bio=2560, ffn_ca3=2560, max_seq_len=4096,
                tied_embeddings=True,
            )
        if key == "1.5b":
            return cls(
                vocab_size=49152, emb_dim=2048, d_model=2048, n_layers=24,
                ca3_layers=(3, 7, 11, 15, 19, 23), n_heads_ca3=16, kv_heads_ca3=8,
                stp_heads=32, stp_dk=32, ffn_bio=5632, ffn_ca3=5632, max_seq_len=4096,
                tied_embeddings=False,
            )
        if key == "7b":
            return cls(
                vocab_size=65536, emb_dim=4096, d_model=4096, n_layers=32,
                ca3_layers=(3, 7, 11, 15, 19, 23, 27, 31), n_heads_ca3=32, kv_heads_ca3=8,
                stp_heads=64, stp_dk=32, ffn_bio=11520, ffn_ca3=12800, max_seq_len=8192,
                tied_embeddings=False,
            )
        raise ValueError(
            f"Unknown preset '{name}'. Choose from: 50m, 150m, loop_150m, loop_300m, loop_1b, 350m, 1.5b, 7b."
        )

    def to_json(self, path: str | Path) -> None:
        d = asdict(self)
        d["ca3_layers"] = list(self.ca3_layers)
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "BioHybridConfig":
        d = json.loads(Path(path).read_text())
        d["ca3_layers"] = tuple(d["ca3_layers"])
        return cls(**d)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (x.shape[-1],), w, self.eps)
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms * self.weight.float()).to(x.dtype)


class DualExpScan(nn.Module):
    """Exact O(1)-state dual-timescale causal exponential scan (fast + slow streams)."""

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


class STPMemory(nn.Module):
    """Activity-silent O(1) Short-Term Plasticity associative working memory."""

    def __init__(self, d: int, n_heads: int = 12, d_k: int = 32):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        inner = n_heads * d_k
        self.norm = RMSNorm(d)
        self.w_q = nn.Linear(d, inner, bias=False)
        self.w_k = nn.Linear(d, inner, bias=False)
        self.w_v = nn.Linear(d, inner, bias=False)
        self.w_depl = nn.Linear(d, n_heads, bias=True)
        self.w_out = nn.Linear(inner, d, bias=False)
        self.decay_logit = nn.Parameter(torch.linspace(0.2, 2.3, n_heads))
        nn.init.constant_(self.w_depl.bias, 0.5)

    def forward(self, x: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        if zero_stp:
            return torch.zeros_like(x)
        B, T, _ = x.shape
        H, K = self.n_heads, self.d_k
        h = self.norm(x)
        q = F.normalize(self.w_q(h).view(B, T, H, K), dim=-1, eps=1e-5)
        k = F.normalize(self.w_k(h).view(B, T, H, K), dim=-1, eps=1e-5)
        v = self.w_v(h).view(B, T, H, K)
        g = torch.sigmoid(self.w_depl(h)).unsqueeze(-1)
        a = 0.72 + 0.265 * torch.sigmoid(self.decay_logit.float())
        v_scale = torch.sqrt((1.0 - a).clamp(min=1e-4)).view(1, 1, H, 1).to(h.dtype)
        v_eff = v * g.to(h.dtype) * v_scale
        y = fused_stp_memory(q.transpose(1, 2), k.transpose(1, 2), v_eff.transpose(1, 2), a)
        return self.w_out(y.transpose(1, 2).contiguous().view(B, T, H * K))

    def prefill(
        self, x: torch.Tensor, zero_stp: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        H, K = self.n_heads, self.d_k
        if zero_stp:
            return (
                torch.zeros_like(x),
                torch.zeros(B, H, K, K, device=x.device, dtype=torch.float32),
            )
        h = self.norm(x)
        q = F.normalize(self.w_q(h).view(B, T, H, K), dim=-1, eps=1e-5)
        k = F.normalize(self.w_k(h).view(B, T, H, K), dim=-1, eps=1e-5)
        v = self.w_v(h).view(B, T, H, K)
        g = torch.sigmoid(self.w_depl(h)).unsqueeze(-1)
        a = 0.72 + 0.265 * torch.sigmoid(self.decay_logit.float())
        v_scale = torch.sqrt((1.0 - a).clamp(min=1e-4)).view(1, 1, H, 1).to(h.dtype)
        v_eff = v * g.to(h.dtype) * v_scale
        q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v_eff.transpose(1, 2)
        y = fused_stp_memory(q_h, k_h, v_h, a)
        out = self.w_out(y.transpose(1, 2).contiguous().view(B, T, H * K))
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
        q = F.normalize(self.w_q(h).view(B, H, K).float(), dim=-1, eps=1e-5)
        k = F.normalize(self.w_k(h).view(B, H, K).float(), dim=-1, eps=1e-5)
        v = self.w_v(h).view(B, H, K).float()
        g = torch.sigmoid(self.w_depl(h)[:, 0, :]).float().unsqueeze(-1)
        a = 0.72 + 0.265 * torch.sigmoid(self.decay_logit.float())
        v_scale = torch.sqrt((1.0 - a).clamp(min=1e-4)).view(1, H, 1)
        v_eff = v * g * v_scale
        S_new = a.view(1, H, 1, 1) * S + k.unsqueeze(-1) * v_eff.unsqueeze(-2)
        y = (q.unsqueeze(-1) * S_new).sum(dim=-2)
        return self.w_out(y.to(h.dtype).reshape(B, 1, H * K)), S_new


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class CA3HippocampalAttention(nn.Module):
    """Causal RoPE Attention with optional GQA (kv_heads < n_heads)."""

    def __init__(self, d: int, n_heads: int = 9, kv_heads: Optional[int] = None, max_seq: int = 1024):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.kv_heads = kv_heads if kv_heads is not None else n_heads
        assert n_heads % self.kv_heads == 0
        self.head_dim = d // n_heads
        self.norm = RMSNorm(d)
        if self.kv_heads == self.n_heads:
            self.qkv = nn.Linear(d, 3 * d, bias=False)
        else:
            kv_dim = self.kv_heads * self.head_dim
            self.qkv = nn.Linear(d, d + 2 * kv_dim, bias=False)
        self.out = nn.Linear(d, d, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(max_seq).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos().view(1, 1, max_seq, -1), persistent=False)
        self.register_buffer("sin_cached", freqs.sin().view(1, 1, max_seq, -1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        if self.kv_heads == self.n_heads:
            q, k, v = self.qkv(h).chunk(3, dim=-1)
        else:
            kv_dim = self.kv_heads * self.head_dim
            q, k, v = self.qkv(h).split([D, kv_dim, kv_dim], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        cos = self.cos_cached[:, :, :T, :].to(q.dtype)
        sin = self.sin_cached[:, :, :T, :].to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.kv_heads != self.n_heads:
            rep = self.n_heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(B, T, D))

    def prefill(
        self, x: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm(x)
        if self.kv_heads == self.n_heads:
            q, k, v = self.qkv(h).chunk(3, dim=-1)
        else:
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
        if self.kv_heads != self.n_heads:
            rep = self.n_heads // self.kv_heads
            k_exp = k.repeat_interleave(rep, dim=1)
            v_exp = v.repeat_interleave(rep, dim=1)
        else:
            k_exp, v_exp = k, v
        y = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(B, T, D))

    def step(
        self, x_1: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, pos: int
    ) -> torch.Tensor:
        B, _, D = x_1.shape
        h = self.norm(x_1)
        if self.kv_heads == self.n_heads:
            q, k, v = self.qkv(h).chunk(3, dim=-1)
        else:
            kv_dim = self.kv_heads * self.head_dim
            q, k, v = self.qkv(h).split([D, kv_dim, kv_dim], dim=-1)
        q = q.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)

        max_seq = k_buf.size(2)
        if pos >= max_seq:
            k_buf[:, :, :-1, :] = k_buf[:, :, 1:, :].clone()
            v_buf[:, :, :-1, :] = v_buf[:, :, 1:, :].clone()
            idx = max_seq - 1
        else:
            idx = pos
        cos = self.cos_cached[:, :, idx : idx + 1, :].to(q.dtype)
        sin = self.sin_cached[:, :, idx : idx + 1, :].to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        k_buf[:, :, idx : idx + 1, :] = k
        v_buf[:, :, idx : idx + 1, :] = v

        ks = k_buf[:, :, : idx + 1, :]
        vs = v_buf[:, :, : idx + 1, :]
        if self.kv_heads != self.n_heads:
            rep = self.n_heads // self.kv_heads
            ks = ks.repeat_interleave(rep, dim=1)
            vs = vs.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, ks, vs, is_causal=False)
        return self.out(y.transpose(1, 2).contiguous().view(B, 1, D))


class DualTimescaleSwiGLU(nn.Module):
    """Fused SwiGLU fed by dual-timescale fast (up) and slow (gate) scan streams."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.norm_b = RMSNorm(d)
        self.norm_a = RMSNorm(d)
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)

    def forward(self, h_fast: torch.Tensor, h_slow: torch.Tensor) -> torch.Tensor:
        g = self.w_gate(self.norm_a(h_slow))
        u = self.w_up(self.norm_b(h_fast))
        return self.w_down(fused_swiglu(g, u))


@dataclass
class BioHybridCache:
    """Exact O(1) STP/Scan state + tiny CA3 KV cache for single-token streaming decode."""

    stp_S: Dict[int, torch.Tensor]
    scan_hf: List[torch.Tensor]
    scan_hs: List[torch.Tensor]
    ca3_k: Dict[int, torch.Tensor]
    ca3_v: Dict[int, torch.Tensor]
    pos: int = 0
    pass_stp_S: Optional[Dict[Tuple[int, int], torch.Tensor]] = None
    pass_scan_hf: Optional[Dict[Tuple[int, int], torch.Tensor]] = None
    pass_scan_hs: Optional[Dict[Tuple[int, int], torch.Tensor]] = None
    pass_ca3_k: Optional[Dict[Tuple[int, int], torch.Tensor]] = None
    pass_ca3_v: Optional[Dict[Tuple[int, int], torch.Tensor]] = None


class BioRecurrentBlock(nn.Module):
    def __init__(self, cfg: BioHybridConfig):
        super().__init__()
        self.stp = STPMemory(cfg.d_model, n_heads=cfg.stp_heads, d_k=cfg.stp_dk)
        self.norm_s = RMSNorm(cfg.d_model)
        self.scan = DualExpScan(cfg.d_model)
        self.mlp = DualTimescaleSwiGLU(cfg.d_model, hidden=cfg.ffn_bio)

    def forward(self, x: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        x = x + self.stp(x, zero_stp=zero_stp)
        hf, hs = self.scan(self.norm_s(x))
        return x + self.mlp(hf, hs)

    def prefill(
        self, x: torch.Tensor, zero_stp: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stp_out, stp_final = self.stp.prefill(x, zero_stp=zero_stp)
        x = x + stp_out
        hf, hs = self.scan(self.norm_s(x))
        return x + self.mlp(hf, hs), stp_final, hf[:, -1, :].float(), hs[:, -1, :].float()

    def step(
        self,
        x_1: torch.Tensor,
        stp_S: torch.Tensor,
        scan_hf: torch.Tensor,
        scan_hs: torch.Tensor,
        zero_stp: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stp_out, stp_new = self.stp.step(x_1, stp_S, zero_stp=zero_stp)
        x_1 = x_1 + stp_out
        hf, hs, hf_new, hs_new = self.scan.step(self.norm_s(x_1), scan_hf, scan_hs)
        return x_1 + self.mlp(hf, hs), stp_new, hf_new, hs_new


class CA3HybridBlock(nn.Module):
    def __init__(self, cfg: BioHybridConfig):
        super().__init__()
        self.attn = CA3HippocampalAttention(
            cfg.d_model, n_heads=cfg.n_heads_ca3, kv_heads=cfg.kv_heads_ca3, max_seq=cfg.max_seq_len
        )
        self.norm_s = RMSNorm(cfg.d_model)
        self.scan = DualExpScan(cfg.d_model)
        self.mlp = DualTimescaleSwiGLU(cfg.d_model, hidden=cfg.ffn_ca3)

    def forward(self, x: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        x = x + self.attn(x)
        hf, hs = self.scan(self.norm_s(x))
        return x + self.mlp(hf, hs)

    def prefill(
        self, x: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.attn.prefill(x, k_buf, v_buf)
        hf, hs = self.scan(self.norm_s(x))
        return x + self.mlp(hf, hs), hf[:, -1, :].float(), hs[:, -1, :].float()

    def step(
        self,
        x_1: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        scan_hf: torch.Tensor,
        scan_hs: torch.Tensor,
        pos: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_1 = x_1 + self.attn.step(x_1, k_buf, v_buf, pos)
        hf, hs, hf_new, hs_new = self.scan.step(self.norm_s(x_1), scan_hf, scan_hs)
        return x_1 + self.mlp(hf, hs), hf_new, hs_new


class BioHybridForCausalLM(nn.Module):
    """3:1 Bio-Recurrent (O(1) STP + DualExpScan) + CA3 Hippocampal Attention Causal LM."""

    def __init__(self, config: BioHybridConfig):
        super().__init__()
        self.config = config
        self.ca3_set = set(config.ca3_layers)
        self.emb = nn.Embedding(config.vocab_size, config.emb_dim)
        self.factorized = config.emb_dim != config.d_model
        if self.factorized:
            self.emb_up = nn.Linear(config.emb_dim, config.d_model, bias=False)
            self.head_dn = nn.Linear(config.d_model, config.emb_dim, bias=False)
        else:
            self.emb_up = None
            self.head_dn = None

        self.blocks = nn.ModuleList(
            [
                CA3HybridBlock(config) if i in self.ca3_set else BioRecurrentBlock(config)
                for i in range(config.n_layers)
            ]
        )
        self.is_looped = config.loop_passes > 1 and config.loop_end > config.loop_start
        if self.is_looped and config.use_kan_bridge:
            self.kan_bridge: Optional[FastKANRecurrenceBridge] = FastKANRecurrenceBridge(
                d_model=config.d_model,
                bottleneck_rank=config.bridge_rank,
                grid_size=config.bridge_grid,
                num_loop_passes=config.loop_passes,
            )
        else:
            self.kan_bridge = None

        if self.is_looped and config.use_attn_res:
            bsize = max(1, config.attn_res_block_size)
            n_pre = max(0, config.loop_start)
            n_core = max(0, config.loop_end - config.loop_start)
            n_coda = max(0, config.n_layers - config.loop_end)
            n_ar = (
                math.ceil(n_pre / bsize)
                + config.loop_passes * math.ceil(n_core / bsize)
                + math.ceil(n_coda / bsize)
            )
            self.attn_res: Optional[nn.ModuleList] = nn.ModuleList(
                [BlockAttnRes(config.d_model, max_blocks=n_ar + 1) for _ in range(n_ar)]
            )
        else:
            self.attn_res = None

        self.norm_f = RMSNorm(config.d_model)
        if not config.tied_embeddings:
            self.lm_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)
        else:
            self.lm_head = None
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        eff_layers = self.config.n_layers
        if self.is_looped:
            eff_layers += (self.config.loop_passes - 1) * (self.config.loop_end - self.config.loop_start)
        for name, m in self.named_modules():
            if "kan_bridge" in name or "attn_res" in name:
                continue
            if isinstance(m, nn.Linear):
                std = 0.02
                if name.endswith(("w_out", "attn.out", "w_down")):
                    std = 0.02 / math.sqrt(2 * eff_layers)
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None and "w_depl" not in name:
                    nn.init.zeros_(m.bias)

    def _apply_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        sc = self.config.logit_softcap
        if sc > 0.0:
            return torch.tanh(logits / sc) * sc
        return logits

    def _proj_head(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            logits = self.lm_head(h)
        else:
            logits = F.linear(h, self.emb.weight)
        return self._apply_softcap(logits)

    def _run_block(self, blk: nn.Module, x: torch.Tensor, zero_stp: bool, ckpt: bool) -> torch.Tensor:
        if ckpt and self.training and torch.is_grad_enabled():
            return torch_checkpoint(blk, x, zero_stp, use_reentrant=False)
        return blk(x, zero_stp=zero_stp)

    def _run_segment(
        self,
        start: int,
        end: int,
        x: torch.Tensor,
        zero_stp: bool,
        ckpt_block: bool,
        bs: Optional[List[torch.Tensor]],
        ar_idx: int,
        ckpt_every2: bool = False,
    ) -> Tuple[torch.Tensor, int]:
        bsize = max(1, self.config.attn_res_block_size)
        for offset, li in enumerate(range(start, end)):
            use_ckpt = ckpt_block or (ckpt_every2 and (li % 2 == 0))
            x = self._run_block(self.blocks[li], x, zero_stp=zero_stp, ckpt=use_ckpt)
            if self.attn_res is not None and bs is not None:
                if (offset + 1) % bsize == 0 or (li + 1) == end:
                    x = self.attn_res[ar_idx](x, bs)
                    bs.append(x)
                    ar_idx += 1
        return x, ar_idx

    def _run_core_pass(
        self,
        p: int,
        x: torch.Tensor,
        zero_stp: bool,
        ckpt_block: bool,
        bs: Optional[List[torch.Tensor]],
        ar_idx: int,
        ckpt_every2: bool = False,
    ) -> Tuple[torch.Tensor, int]:
        if p > 0 and self.kan_bridge is not None:
            x = self.kan_bridge(x, pass_idx=p - 1)
        return self._run_segment(
            self.config.loop_start,
            self.config.loop_end,
            x,
            zero_stp,
            ckpt_block,
            bs,
            ar_idx,
            ckpt_every2=ckpt_every2,
        )

    def forward_hidden(
        self,
        ids: torch.Tensor,
        zero_stp: bool = False,
        return_pass_hiddens: bool = False,
        checkpoint_mode: str = "none",
    ):
        x = self.emb(ids)
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))
        if self.factorized:
            x = self.emb_up(x)

        if not self.is_looped:
            ckpt_blk = checkpoint_mode == "block"
            for blk in self.blocks:
                x = self._run_block(blk, x, zero_stp=zero_stp, ckpt=ckpt_blk)
            h = self.norm_f(x)
            if self.factorized:
                h = self.head_dn(h)
            return (h, [h]) if return_pass_hiddens else h

        ckpt_blk = checkpoint_mode == "block"
        ckpt_every2 = checkpoint_mode == "every2"
        ckpt_pass_all = checkpoint_mode == "pass" and self.training and torch.is_grad_enabled()
        ckpt_pass_0 = checkpoint_mode == "pass0" and self.training and torch.is_grad_enabled()
        ckpt_pass_01 = checkpoint_mode == "pass01" and self.training and torch.is_grad_enabled()
        bs: Optional[List[torch.Tensor]] = [] if self.attn_res is not None else None
        ar_idx = 0

        # Prelude
        x, ar_idx = self._run_segment(
            0, self.config.loop_start, x, zero_stp, ckpt_blk, bs, ar_idx, ckpt_every2=ckpt_every2
        )

        # Looped middle core
        pass_hiddens: List[torch.Tensor] = []
        bsize = max(1, self.config.attn_res_block_size)
        n_core = self.config.loop_end - self.config.loop_start
        ar_per_pass = math.ceil(n_core / bsize) if self.attn_res is not None else 0
        for p in range(self.config.loop_passes):
            ckpt_this_pass = ckpt_pass_all or (ckpt_pass_0 and p == 0) or (ckpt_pass_01 and p in (0, 1))
            if ckpt_this_pass:
                if bs is not None:
                    # Checkpoint pure block pass; AttnRes operates cleanly outside with stacked snapshot
                    x_in = x
                    prev_len = len(bs)
                    if p > 0 and self.kan_bridge is not None:
                        x_in = self.kan_bridge(x_in, pass_idx=p - 1)
                    bs_snap = tuple(bs)
                    ar_start = ar_idx

                    def _pass_fn(inp: torch.Tensor, *prev_states: torch.Tensor, _ar0: int = ar_start):
                        cur = inp
                        local_bs = list(prev_states)
                        ai = _ar0
                        for off, li in enumerate(range(self.config.loop_start, self.config.loop_end)):
                            cur = self.blocks[li](cur, zero_stp=zero_stp)
                            if (off + 1) % bsize == 0 or (li + 1) == self.config.loop_end:
                                cur = self.attn_res[ai](cur, local_bs)
                                local_bs.append(cur)
                                ai += 1
                        return (cur, *local_bs[prev_len:])

                    outs = torch_checkpoint(_pass_fn, x_in, *bs_snap, use_reentrant=False)
                    x = outs[0]
                    bs.extend(outs[1:])
                    ar_idx += ar_per_pass
                else:
                    def _pass_no_ar(inp: torch.Tensor, _p: int = p):
                        cur = inp
                        if _p > 0 and self.kan_bridge is not None:
                            cur = self.kan_bridge(cur, pass_idx=_p - 1)
                        for li in range(self.config.loop_start, self.config.loop_end):
                            cur = self.blocks[li](cur, zero_stp=zero_stp)
                        return cur

                    x = torch_checkpoint(_pass_no_ar, x, use_reentrant=False)
            else:
                x, ar_idx = self._run_core_pass(
                    p, x, zero_stp, ckpt_blk, bs, ar_idx, ckpt_every2=ckpt_every2
                )
            if return_pass_hiddens:
                pass_hiddens.append(x)

        # Coda
        x, ar_idx = self._run_segment(
            self.config.loop_end,
            self.config.n_layers,
            x,
            zero_stp,
            ckpt_blk,
            bs,
            ar_idx,
            ckpt_every2=ckpt_every2,
        )

        h = self.norm_f(x)
        if self.factorized:
            h = self.head_dn(h)
        if return_pass_hiddens:
            return h, pass_hiddens
        return h

    def forward(self, ids: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        return self._proj_head(self.forward_hidden(ids, zero_stp=zero_stp))

    def _ce_chunk(self, h_c: torch.Tensor, y_c: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        logits_c = F.linear(h_c, w)
        sc = self.config.logit_softcap
        if sc > 0.0:
            logits_c = torch.tanh(logits_c * (1.0 / sc)) * sc
        return F.cross_entropy(logits_c.float(), y_c, reduction="sum")

    def _chunked_ce(self, h_flat: torch.Tensor, y_flat: torch.Tensor) -> torch.Tensor:
        n_toks = y_flat.numel()
        chunk = self.config.ce_chunk_toks
        loss_sum = torch.zeros((), device=h_flat.device, dtype=torch.float32)
        can_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and n_toks > chunk
            and (self.lm_head is None or self.lm_head.bias is None)
        )
        w = self.lm_head.weight if self.lm_head is not None else self.emb.weight
        for start in range(0, n_toks, chunk):
            end = min(start + chunk, n_toks)
            if can_ckpt:
                loss_sum = loss_sum + torch_checkpoint(
                    self._ce_chunk, h_flat[start:end], y_flat[start:end], w, use_reentrant=False
                )
            elif self.lm_head is not None and self.lm_head.bias is not None:
                logits_c = self.lm_head(h_flat[start:end])
                sc = self.config.logit_softcap
                if sc > 0.0:
                    logits_c = torch.tanh(logits_c * (1.0 / sc)) * sc
                loss_sum = loss_sum + F.cross_entropy(logits_c.float(), y_flat[start:end], reduction="sum")
            else:
                loss_sum = loss_sum + self._ce_chunk(h_flat[start:end], y_flat[start:end], w)
        return loss_sum / float(n_toks)

    def chunked_loss(
        self, ids: torch.Tensor, targets: torch.Tensor, zero_stp: bool = False, checkpoint_mode: str = "none"
    ) -> torch.Tensor:
        h = self.forward_hidden(ids, zero_stp=zero_stp, checkpoint_mode=checkpoint_mode)
        return self._chunked_ce(h.reshape(-1, self.config.emb_dim), targets.reshape(-1))

    def chunked_multipass_loss(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor,
        pass_weights: Tuple[float, ...] = (0.15, 0.25, 0.60),
        aux_subsample: float = 0.25,
        zero_stp: bool = False,
        checkpoint_mode: str = "none",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        h_final, pass_hiddens = self.forward_hidden(
            ids, zero_stp=zero_stp, return_pass_hiddens=True, checkpoint_mode=checkpoint_mode
        )
        y_flat = targets.reshape(-1)
        n_toks = y_flat.numel()
        losses_info: Dict[str, float] = {}

        l_final = self._chunked_ce(h_final.reshape(-1, self.config.emb_dim), y_flat)
        w_final = float(pass_weights[-1]) if pass_weights else 1.0
        total_loss = w_final * l_final
        losses_info[f"p{len(pass_hiddens)}"] = float(l_final.detach().item())

        stride = max(1, int(round(1.0 / max(aux_subsample, 1e-4)))) if aux_subsample < 1.0 else 1
        for p in range(len(pass_hiddens) - 1):
            wp = float(pass_weights[p]) if p < len(pass_weights) else 0.0
            if wp <= 0.0:
                continue
            hp_flat = pass_hiddens[p].reshape(-1, self.config.d_model)
            if stride > 1:
                hp_sel = hp_flat[p % stride :: stride]
                y_sel = y_flat[p % stride :: stride]
            else:
                hp_sel = hp_flat
                y_sel = y_flat
            hp_n = self.norm_f(hp_sel)
            if self.factorized:
                hp_n = self.head_dn(hp_n)
            lp = self._chunked_ce(hp_n, y_sel)
            total_loss = total_loss + wp * lp
            losses_info[f"p{p + 1}"] = float(lp.detach().item())

        return total_loss, losses_info

    def count_params(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        vocab = self.emb.weight.numel()
        if self.factorized:
            vocab += self.emb_up.weight.numel() + self.head_dn.weight.numel()
        if self.lm_head is not None:
            vocab += self.lm_head.weight.numel()
        return {"total": total, "vocab": vocab, "body": total - vocab}

    def _logical_layer_passes(self) -> List[Tuple[int, int]]:
        if not self.is_looped:
            return [(i, 0) for i in range(self.config.n_layers)]
        seq: List[Tuple[int, int]] = [(i, 0) for i in range(self.config.loop_start)]
        for p in range(self.config.loop_passes):
            for i in range(self.config.loop_start, self.config.loop_end):
                seq.append((i, p))
        for i in range(self.config.loop_end, self.config.n_layers):
            seq.append((i, 0))
        return seq

    def kv_cache_bytes_per_tok_bf16(self) -> int:
        kv_h = self.config.kv_heads_ca3 if self.config.kv_heads_ca3 is not None else self.config.n_heads_ca3
        head_dim = self.config.d_model // self.config.n_heads_ca3
        n_ca3_passes = sum(1 for i, _ in self._logical_layer_passes() if i in self.ca3_set)
        return 2 * n_ca3_passes * kv_h * head_dim * 2

    def stp_state_fixed_bytes_fp32(self) -> int:
        n_bio_passes = sum(1 for i, _ in self._logical_layer_passes() if i not in self.ca3_set)
        return n_bio_passes * self.config.stp_heads * self.config.stp_dk * self.config.stp_dk * 4

    def init_cache(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> BioHybridCache:
        cfg = self.config
        if device is None:
            device = self.emb.weight.device
        if dtype is None:
            dtype = self.emb.weight.dtype
        kv_h = cfg.kv_heads_ca3 if cfg.kv_heads_ca3 is not None else cfg.n_heads_ca3
        head_dim = cfg.d_model // cfg.n_heads_ca3
        if not self.is_looped:
            stp_S = {
                i: torch.zeros(batch_size, cfg.stp_heads, cfg.stp_dk, cfg.stp_dk, device=device, dtype=torch.float32)
                for i in range(cfg.n_layers)
                if i not in self.ca3_set
            }
            scan_hf = [torch.zeros(batch_size, cfg.d_model, device=device, dtype=torch.float32) for _ in range(cfg.n_layers)]
            scan_hs = [torch.zeros(batch_size, cfg.d_model, device=device, dtype=torch.float32) for _ in range(cfg.n_layers)]
            ca3_k = {
                i: torch.zeros(batch_size, kv_h, cfg.max_seq_len, head_dim, device=device, dtype=dtype)
                for i in self.ca3_set
            }
            ca3_v = {
                i: torch.zeros(batch_size, kv_h, cfg.max_seq_len, head_dim, device=device, dtype=dtype)
                for i in self.ca3_set
            }
            return BioHybridCache(stp_S=stp_S, scan_hf=scan_hf, scan_hs=scan_hs, ca3_k=ca3_k, ca3_v=ca3_v, pos=0)

        slots = self._logical_layer_passes()
        pass_stp_S = {
            key: torch.zeros(batch_size, cfg.stp_heads, cfg.stp_dk, cfg.stp_dk, device=device, dtype=torch.float32)
            for key in slots
            if key[0] not in self.ca3_set
        }
        pass_scan_hf = {
            key: torch.zeros(batch_size, cfg.d_model, device=device, dtype=torch.float32)
            for key in slots
        }
        pass_scan_hs = {
            key: torch.zeros(batch_size, cfg.d_model, device=device, dtype=torch.float32)
            for key in slots
        }
        pass_ca3_k = {
            key: torch.zeros(batch_size, kv_h, cfg.max_seq_len, head_dim, device=device, dtype=dtype)
            for key in slots
            if key[0] in self.ca3_set
        }
        pass_ca3_v = {
            key: torch.zeros(batch_size, kv_h, cfg.max_seq_len, head_dim, device=device, dtype=dtype)
            for key in slots
            if key[0] in self.ca3_set
        }
        return BioHybridCache(
            stp_S={}, scan_hf=[], scan_hs=[], ca3_k={}, ca3_v={}, pos=0,
            pass_stp_S=pass_stp_S, pass_scan_hf=pass_scan_hf, pass_scan_hs=pass_scan_hs,
            pass_ca3_k=pass_ca3_k, pass_ca3_v=pass_ca3_v,
        )

    def _step_segment(
        self,
        start: int,
        end: int,
        pass_idx: int,
        x: torch.Tensor,
        cache: BioHybridCache,
        pos: int,
        zero_stp: bool,
        bs: Optional[List[torch.Tensor]],
        ar_idx: int,
    ) -> Tuple[torch.Tensor, int]:
        bsize = max(1, self.config.attn_res_block_size)
        for offset, i in enumerate(range(start, end)):
            key = (i, pass_idx)
            blk = self.blocks[i]
            if i in self.ca3_set:
                x, hf_n, hs_n = blk.step(
                    x,
                    cache.pass_ca3_k[key],
                    cache.pass_ca3_v[key],
                    cache.pass_scan_hf[key],
                    cache.pass_scan_hs[key],
                    pos,
                )
            else:
                x, s_n, hf_n, hs_n = blk.step(
                    x,
                    cache.pass_stp_S[key],
                    cache.pass_scan_hf[key],
                    cache.pass_scan_hs[key],
                    zero_stp=zero_stp,
                )
                cache.pass_stp_S[key] = s_n
            cache.pass_scan_hf[key] = hf_n
            cache.pass_scan_hs[key] = hs_n
            if self.attn_res is not None and bs is not None:
                if (offset + 1) % bsize == 0 or (i + 1) == end:
                    x = self.attn_res[ar_idx](x, bs)
                    bs.append(x)
                    ar_idx += 1
        return x, ar_idx

    def _prefill_segment(
        self,
        start: int,
        end: int,
        pass_idx: int,
        x: torch.Tensor,
        cache: BioHybridCache,
        zero_stp: bool,
        bs: Optional[List[torch.Tensor]],
        ar_idx: int,
    ) -> Tuple[torch.Tensor, int]:
        bsize = max(1, self.config.attn_res_block_size)
        for offset, i in enumerate(range(start, end)):
            key = (i, pass_idx)
            blk = self.blocks[i]
            if i in self.ca3_set:
                x, hf_n, hs_n = blk.prefill(
                    x,
                    cache.pass_ca3_k[key],
                    cache.pass_ca3_v[key],
                )
            else:
                x, s_n, hf_n, hs_n = blk.prefill(x, zero_stp=zero_stp)
                cache.pass_stp_S[key] = s_n
            cache.pass_scan_hf[key] = hf_n
            cache.pass_scan_hs[key] = hs_n
            if self.attn_res is not None and bs is not None:
                if (offset + 1) % bsize == 0 or (i + 1) == end:
                    x = self.attn_res[ar_idx](x, bs)
                    bs.append(x)
                    ar_idx += 1
        return x, ar_idx

    def prefill_cache(
        self, tok_ids: torch.Tensor, cache: BioHybridCache, zero_stp: bool = False
    ) -> torch.Tensor:
        """Exact parallel prompt prefill populating BioHybridCache. Returns last-token logits [B, 1, V]."""
        T = tok_ids.size(1)
        assert cache.pos == 0, f"prefill_cache requires empty cache (pos=0), got {cache.pos}"
        assert T <= self.config.max_seq_len, f"prompt length {T} exceeds max_seq_len {self.config.max_seq_len}"
        x = self.emb(tok_ids)
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))
        if self.factorized:
            x = self.emb_up(x)
        if not self.is_looped:
            for i, blk in enumerate(self.blocks):
                if i in self.ca3_set:
                    x, hf_n, hs_n = blk.prefill(x, cache.ca3_k[i], cache.ca3_v[i])
                else:
                    x, s_n, hf_n, hs_n = blk.prefill(x, zero_stp=zero_stp)
                    cache.stp_S[i] = s_n
                cache.scan_hf[i] = hf_n
                cache.scan_hs[i] = hs_n
        else:
            bs: Optional[List[torch.Tensor]] = [] if self.attn_res is not None else None
            ar_idx = 0
            x, ar_idx = self._prefill_segment(0, self.config.loop_start, 0, x, cache, zero_stp, bs, ar_idx)
            for p in range(self.config.loop_passes):
                if p > 0 and self.kan_bridge is not None:
                    x = self.kan_bridge(x, pass_idx=p - 1)
                x, ar_idx = self._prefill_segment(
                    self.config.loop_start, self.config.loop_end, p, x, cache, zero_stp, bs, ar_idx
                )
            x, ar_idx = self._prefill_segment(
                self.config.loop_end, self.config.n_layers, 0, x, cache, zero_stp, bs, ar_idx
            )
        cache.pos = T
        h = self.norm_f(x[:, -1:, :])
        if self.factorized:
            h = self.head_dn(h)
        return self._proj_head(h)

    def forward_step(
        self, tok_ids_1: torch.Tensor, cache: BioHybridCache, zero_stp: bool = False
    ) -> torch.Tensor:
        """Single-token exact O(1) STP/Scan + cached CA3 decode. tok_ids_1: [B, 1]."""
        x = self.emb(tok_ids_1)
        if self.factorized:
            x = self.emb_up(x)
        pos = cache.pos
        if not self.is_looped:
            for i, blk in enumerate(self.blocks):
                if i in self.ca3_set:
                    x, hf_n, hs_n = blk.step(x, cache.ca3_k[i], cache.ca3_v[i], cache.scan_hf[i], cache.scan_hs[i], pos)
                else:
                    x, s_n, hf_n, hs_n = blk.step(x, cache.stp_S[i], cache.scan_hf[i], cache.scan_hs[i], zero_stp=zero_stp)
                    cache.stp_S[i] = s_n
                cache.scan_hf[i] = hf_n
                cache.scan_hs[i] = hs_n
        else:
            bs: Optional[List[torch.Tensor]] = [] if self.attn_res is not None else None
            ar_idx = 0
            x, ar_idx = self._step_segment(0, self.config.loop_start, 0, x, cache, pos, zero_stp, bs, ar_idx)
            for p in range(self.config.loop_passes):
                if p > 0 and self.kan_bridge is not None:
                    x = self.kan_bridge(x, pass_idx=p - 1)
                x, ar_idx = self._step_segment(
                    self.config.loop_start, self.config.loop_end, p, x, cache, pos, zero_stp, bs, ar_idx
                )
            x, ar_idx = self._step_segment(
                self.config.loop_end, self.config.n_layers, 0, x, cache, pos, zero_stp, bs, ar_idx
            )
        cache.pos = pos + 1
        h = self.norm_f(x)
        if self.factorized:
            h = self.head_dn(h)
        return self._proj_head(h)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = 0,
        use_cache: bool = True,
        zero_stp: bool = False,
    ) -> torch.Tensor:
        self.eval()
        ids = input_ids.clone()
        cache = self.init_cache(ids.size(0), device=ids.device, dtype=self.emb.weight.dtype) if use_cache else None
        if cache is not None:
            logits = self.prefill_cache(ids, cache, zero_stp=zero_stp)[:, -1, :].float()
        for step_i in range(max_new_tokens):
            if cache is None:
                ctx = ids[:, -self.config.max_seq_len :]
                logits = self._proj_head(self.forward_hidden(ctx, zero_stp=zero_stp)[:, -1, :]).float()
            elif step_i > 0:
                logits = self.forward_step(ids[:, -1:], cache, zero_stp=zero_stp)[:, -1, :].float()
            if repetition_penalty != 1.0:
                for b in range(ids.size(0)):
                    seen = ids[b].unique()
                    logits[b, seen] = torch.where(
                        logits[b, seen] > 0,
                        logits[b, seen] / repetition_penalty,
                        logits[b, seen] * repetition_penalty,
                    )
            if temperature <= 1e-5:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                sp, si = torch.sort(probs, descending=True, dim=-1)
                cdf = torch.cumsum(sp, dim=-1)
                drop = cdf > top_p
                drop[..., 1:] = drop[..., :-1].clone()
                drop[..., 0] = False
                sp = sp.masked_fill(drop, 0.0)
                sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                next_tok = si.gather(-1, torch.multinomial(sp, num_samples=1))
            ids = torch.cat([ids, next_tok], dim=-1)
            if eos_token_id is not None and ids.size(0) == 1 and int(next_tok.item()) == eos_token_id:
                break
        return ids
