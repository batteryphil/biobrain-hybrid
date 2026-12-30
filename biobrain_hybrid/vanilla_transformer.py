"""Clean Llama-3 / SmolLM2-style GQA Vanilla Transformer baseline for apples-to-apples comparisons."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VanillaTransformerConfig:
    vocab_size: int = 49152
    d_model: int = 768
    n_layers: int = 16
    n_heads: int = 12
    kv_heads: int = 4
    ffn_dim: int = 2336
    max_seq_len: int = 2048
    tied_embeddings: bool = True
    ce_chunk_toks: int = 1024
    logit_softcap: float = 30.0
    rope_theta: float = 10000.0
    loop_passes: int = 1  # Interface parity with BioHybridConfig / eval_benchmarks.py

    @classmethod
    def from_preset(cls, name: str) -> "VanillaTransformerConfig":
        key = name.lower().strip()
        if key == "vanilla_150m":
            return cls(d_model=768, n_layers=16, n_heads=12, kv_heads=4, ffn_dim=2336)
        if key == "vanilla_24l_150m":
            return cls(d_model=768, n_layers=24, n_heads=12, kv_heads=4, ffn_dim=1344)
        if key == "vanilla_24l_203m":
            return cls(d_model=768, n_layers=24, n_heads=12, kv_heads=4, ffn_dim=2304)
        raise ValueError(
            f"Unknown VanillaTransformerConfig preset '{name}'. "
            "Valid: vanilla_150m, vanilla_24l_150m, vanilla_24l_203m"
        )

    def to_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> "VanillaTransformerConfig":
        data = json.loads(Path(path).read_text())
        return cls(**data)


class VanillaTransformerCache:
    """Pre-allocated BF16/FP32 KV cache matching BioHybridCache's mutable step interface."""

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.k_caches: List[torch.Tensor] = [
            torch.zeros(batch_size, kv_heads, max_seq_len, head_dim, device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        self.v_caches: List[torch.Tensor] = [
            torch.zeros(batch_size, kv_heads, max_seq_len, head_dim, device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        self.max_seq_len = max_seq_len
        self.pos = 0

    def reset(self) -> None:
        self.pos = 0
        for kc, vc in zip(self.k_caches, self.v_caches):
            kc.zero_()
            vc.zero_()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Standard half-split RoPE on (B, H, T, hd)."""
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class VanillaGQABlock(nn.Module):
    def __init__(self, cfg: VanillaTransformerConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        assert cfg.n_heads % cfg.kv_heads == 0, "n_heads must be divisible by kv_heads"
        self.n_heads = cfg.n_heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.d_model = cfg.d_model

        self.norm1 = RMSNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.norm2 = RMSNorm(cfg.d_model)
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seqlen, self.kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.o_proj(y.transpose(1, 2).contiguous().view(bsz, seqlen, dim))

        h = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos: int,
    ) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        assert seqlen == 1, f"forward_step expects T=1, got T={seqlen}"
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos_t, sin_t)
        k = _apply_rope(k, cos_t, sin_t)
        k_cache[:, :, pos : pos + 1, :] = k.to(k_cache.dtype)
        v_cache[:, :, pos : pos + 1, :] = v.to(v_cache.dtype)
        k_ctx = k_cache[:, :, : pos + 1, :].to(q.dtype)
        v_ctx = v_cache[:, :, : pos + 1, :].to(q.dtype)
        y = F.scaled_dot_product_attention(q, k_ctx, v_ctx, is_causal=False, enable_gqa=True)
        x = x + self.o_proj(y.transpose(1, 2).contiguous().view(bsz, 1, dim))

        h = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x


class VanillaTransformerForCausalLM(nn.Module):
    """Standard Pre-Norm GQA Transformer (RoPE + RMSNorm + SwiGLU + tied emb + softcap)."""

    def __init__(self, cfg: VanillaTransformerConfig) -> None:
        super().__init__()
        self.config = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([VanillaGQABlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)

        head_dim = cfg.d_model // cfg.n_heads
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(cfg.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.w_down.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(mod: nn.Module) -> None:
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def _softcap(self, logits: torch.Tensor) -> torch.Tensor:
        cap = self.config.logit_softcap
        if cap and cap > 0.0:
            return cap * torch.tanh(logits / cap)
        return logits

    def forward_body(self, x: torch.Tensor) -> torch.Tensor:
        seqlen = x.size(1)
        if seqlen > self.config.max_seq_len:
            raise ValueError(f"Sequence length {seqlen} exceeds max_seq_len {self.config.max_seq_len}")
        cos = self.cos[:, :, :seqlen, :]
        sin = self.sin[:, :, :seqlen, :]
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h, cos, sin)
        return self.norm_f(h)

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_body(x)

    def _chunked_ce(self, h_flat: torch.Tensor, y_flat: torch.Tensor) -> torch.Tensor:
        chunk = max(1, int(self.config.ce_chunk_toks))
        n_toks = h_flat.size(0)
        loss_sum = h_flat.new_zeros((), dtype=torch.float32)
        for i in range(0, n_toks, chunk):
            hc = h_flat[i : i + chunk]
            yc = y_flat[i : i + chunk]
            logits = self._softcap(F.linear(hc, self.tok_emb.weight))
            loss_sum = loss_sum + F.cross_entropy(logits.float(), yc, reduction="sum")
        return loss_sum / float(n_toks)

    def chunked_loss(self, x: torch.Tensor, y: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        h = self.forward_body(x)
        return self._chunked_ce(h.reshape(-1, self.config.d_model), y.reshape(-1))

    def forward(self, x: torch.Tensor, zero_stp: bool = False) -> torch.Tensor:
        h = self.forward_body(x)
        logits = F.linear(h, self.tok_emb.weight)
        return self._softcap(logits)

    def init_cache(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_seq_len: Optional[int] = None,
    ) -> VanillaTransformerCache:
        msl = self.config.max_seq_len if max_seq_len is None else int(max_seq_len)
        head_dim = self.config.d_model // self.config.n_heads
        return VanillaTransformerCache(
            n_layers=self.config.n_layers,
            batch_size=batch_size,
            kv_heads=self.config.kv_heads,
            max_seq_len=msl,
            head_dim=head_dim,
            device=device,
            dtype=dtype,
        )

    def forward_step(self, tok_ids: torch.Tensor, cache: VanillaTransformerCache) -> torch.Tensor:
        pos = cache.pos
        if pos >= cache.max_seq_len:
            raise ValueError(f"KV cache full at pos={pos} (max_seq_len={cache.max_seq_len})")
        cos_t = self.cos[:, :, pos : pos + 1, :]
        sin_t = self.sin[:, :, pos : pos + 1, :]
        h = self.tok_emb(tok_ids)
        for idx, blk in enumerate(self.blocks):
            h = blk.forward_step(h, cos_t, sin_t, cache.k_caches[idx], cache.v_caches[idx], pos)
        cache.pos = pos + 1
        h = self.norm_f(h)
        return self._softcap(F.linear(h, self.tok_emb.weight))

    def count_params(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        vocab = self.tok_emb.weight.numel()
        return {"total": total, "vocab": vocab, "body": total - vocab}

    def kv_cache_bytes_per_tok_bf16(self) -> int:
        head_dim = self.config.d_model // self.config.n_heads
        return self.config.n_layers * 2 * self.config.kv_heads * head_dim * 2
