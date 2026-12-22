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

from .kernels import fused_dual_exp_scan, fused_stp_memory, fused_swiglu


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
        raise ValueError(f"Unknown preset '{name}'. Choose from: 50m, 150m, 350m, 1.5b, 7b.")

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
        q = F.normalize(self.w_q(h).view(B, T, H, K).float(), dim=-1, eps=1e-5).to(h.dtype)
        k = F.normalize(self.w_k(h).view(B, T, H, K).float(), dim=-1, eps=1e-5).to(h.dtype)
        v = self.w_v(h).view(B, T, H, K)
        g = torch.sigmoid(self.w_depl(h)).unsqueeze(-1)
        a = 0.72 + 0.265 * torch.sigmoid(self.decay_logit.float())
        v_scale = torch.sqrt((1.0 - a).clamp(min=1e-4)).view(1, 1, H, 1).to(h.dtype)
        v_eff = v * g.to(h.dtype) * v_scale
        y = fused_stp_memory(q.transpose(1, 2), k.transpose(1, 2), v_eff.transpose(1, 2), a)
        return self.w_out(y.transpose(1, 2).contiguous().view(B, T, H * K))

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
        self.norm_f = RMSNorm(config.d_model)
        if not config.tied_embeddings:
            self.lm_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)
        else:
            self.lm_head = None
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = 0.02
                if name.endswith(("w_out", "attn.out", "w_down")):
                    std = 0.02 / math.sqrt(2 * self.config.n_layers)
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None and "w_depl" not in name:
                    nn.init.zeros_(m.bias)

    def _proj_head(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(h)
        return F.linear(h, self.emb.weight)

    def forward_hidden(self, ids: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        x = self.emb(ids)
        if self.factorized:
            x = self.emb_up(x)
        for blk in self.blocks:
            x = blk(x, zero_stp=zero_stp)
        h = self.norm_f(x)
        if self.factorized:
            h = self.head_dn(h)
        return h

    def forward(self, ids: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        return self._proj_head(self.forward_hidden(ids, zero_stp=zero_stp))

    def chunked_loss(
        self, ids: torch.Tensor, targets: torch.Tensor, zero_stp: bool = False
    ) -> torch.Tensor:
        h = self.forward_hidden(ids, zero_stp=zero_stp)
        h_flat = h.reshape(-1, self.config.emb_dim)
        y_flat = targets.reshape(-1)
        n_toks = y_flat.numel()
        chunk = self.config.ce_chunk_toks
        loss_sum = torch.zeros((), device=ids.device, dtype=torch.float32)
        for start in range(0, n_toks, chunk):
            end = min(start + chunk, n_toks)
            logits_c = self._proj_head(h_flat[start:end]).float()
            loss_sum = loss_sum + F.cross_entropy(logits_c, y_flat[start:end], reduction="sum")
        return loss_sum / float(n_toks)

    def count_params(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        vocab = self.emb.weight.numel()
        if self.factorized:
            vocab += self.emb_up.weight.numel() + self.head_dn.weight.numel()
        if self.lm_head is not None:
            vocab += self.lm_head.weight.numel()
        return {"total": total, "vocab": vocab, "body": total - vocab}

    def kv_cache_bytes_per_tok_bf16(self) -> int:
        kv_h = self.config.kv_heads_ca3 if self.config.kv_heads_ca3 is not None else self.config.n_heads_ca3
        head_dim = self.config.d_model // self.config.n_heads_ca3
        return 2 * len(self.ca3_set) * kv_h * head_dim * 2

    def stp_state_fixed_bytes_fp32(self) -> int:
        n_bio = self.config.n_layers - len(self.ca3_set)
        return n_bio * self.config.stp_heads * self.config.stp_dk * self.config.stp_dk * 4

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

    def forward_step(
        self, tok_ids_1: torch.Tensor, cache: BioHybridCache, zero_stp: bool = False
    ) -> torch.Tensor:
        """Single-token exact O(1) STP/Scan + cached CA3 decode. tok_ids_1: [B, 1]."""
        x = self.emb(tok_ids_1)
        if self.factorized:
            x = self.emb_up(x)
        pos = cache.pos
        for i, blk in enumerate(self.blocks):
            if i in self.ca3_set:
                x, hf_n, hs_n = blk.step(x, cache.ca3_k[i], cache.ca3_v[i], cache.scan_hf[i], cache.scan_hs[i], pos)
            else:
                x, s_n, hf_n, hs_n = blk.step(x, cache.stp_S[i], cache.scan_hf[i], cache.scan_hs[i], zero_stp=zero_stp)
                cache.stp_S[i] = s_n
            cache.scan_hf[i] = hf_n
            cache.scan_hs[i] = hs_n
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
            logits = None
            for t in range(ids.size(1)):
                logits = self.forward_step(ids[:, t : t + 1], cache, zero_stp=zero_stp)[:, -1, :].float()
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
