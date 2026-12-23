"""Training-only Hybrid JEPA (Joint Embedding Predictive Architecture) module for BioBrain-Hybrid.

Zero inference overhead: the predictor is completely stripped at eval/deploy time.
Supports four latent predictive objectives:
  - ``infonce``: stop-grad causal future-span InfoNCE contrastive JEPA (collapse-proof).
  - ``vicreg``: cosine + variance hinge + covariance decorrelation (no negatives needed).
  - ``ema_infonce``: InfoNCE with a slow EMA target projector (I-JEPA style stabilization).
  - ``dual_loop``: ``ema_infonce`` multi-horizon future-span JEPA + Pass-1 -> Pass-2
    loop-refinement InfoNCE JEPA that trains the FastKANRecurrenceBridge & looped core.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class JEPAConfig:
    mode: str = "ema_infonce"  # "infonce" | "vicreg" | "ema_infonce" | "dual_loop"
    horizons: Tuple[int, ...] = (4, 8)
    proj_dim: int = 256
    n_anchors: int = 512
    temperature: float = 0.07
    ema_decay: float = 0.99
    loop_weight: float = 0.35
    vicreg_var_w: float = 1.0
    vicreg_cov_w: float = 0.04
    tap: str = "post_coda"  # "post_coda" (h_final) | "pre_coda" (pass_hiddens[-1])


class _RMSNorm(nn.Module):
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


class _Projector(nn.Module):
    def __init__(self, d_model: int, proj_dim: int):
        super().__init__()
        self.norm = _RMSNorm(d_model)
        self.proj = nn.Linear(d_model, proj_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))


def _build_future_span_targets(h: torch.Tensor, horizon: int) -> torch.Tensor:
    """Strictly causal future-span targets: out[:, t, :] = mean(h[:, t+1 : t+1+H, :]).detach().

    Returns shape ``[B, T - horizon, D]`` aligned with anchor positions ``0 .. T - horizon - 1``.
    """
    hd = h.detach()
    if horizon <= 1:
        return hd[:, 1:, :]
    # Slice [1:] so index 0 of avg_pool1d covers [1 .. H] inclusive (strictly future of t=0).
    pooled = F.avg_pool1d(hd[:, 1:, :].transpose(1, 2), kernel_size=horizon, stride=1)
    return pooled.transpose(1, 2)


def _infonce_loss(
    pred: torch.Tensor, tgt: torch.Tensor, temperature: float
) -> Tuple[torch.Tensor, float]:
    pn = F.normalize(pred.float(), dim=-1)
    tn = F.normalize(tgt.float(), dim=-1)
    logits = (pn @ tn.t()) * (1.0 / max(temperature, 1e-4))
    labels = torch.arange(pn.size(0), device=pn.device)
    loss = F.cross_entropy(logits, labels)
    with torch.no_grad():
        top1 = (logits.argmax(dim=-1) == labels).float().mean().item()
    return loss, float(top1)


def _vicreg_loss(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    var_w: float,
    cov_w: float,
) -> Tuple[torch.Tensor, float]:
    pf = pred.float()
    tf = tgt.float()
    pn = F.normalize(pf, dim=-1)
    tn = F.normalize(tf, dim=-1)
    inv_loss = (1.0 - (pn * tn).sum(dim=-1)).mean()

    # Variance floor on centered predictor outputs (prevents collapse to constant vector).
    p_std = torch.sqrt(pf.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - p_std).mean()

    # Off-diagonal covariance decorrelation.
    n, d = pf.shape
    pc = pf - pf.mean(dim=0, keepdim=True)
    cov = (pc.t() @ pc) / max(1, n - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = off.pow(2).sum() / float(d)

    total = inv_loss + var_w * var_loss + cov_w * cov_loss
    with torch.no_grad():
        top1 = ((pn @ tn.t()).argmax(dim=-1) == torch.arange(n, device=pn.device)).float().mean().item()
    return total, float(top1)


@torch.no_grad()
def representation_metrics(h: torch.Tensor, max_tokens: int = 256) -> Dict[str, float]:
    """Compute effective rank (exp entropy of singular values) and mean off-diagonal cosine."""
    flat = h.detach().reshape(-1, h.size(-1)).float()
    if flat.size(0) > max_tokens:
        idx = torch.linspace(0, flat.size(0) - 1, max_tokens, device=flat.device).long()
        flat = flat[idx]
    centered = flat - flat.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    p = (sv / sv.sum().clamp(min=1e-12)).clamp(min=1e-12)
    eff_rank = float(torch.exp(-(p * p.log()).sum()).item())

    normed = F.normalize(flat, dim=-1)
    sim = normed @ normed.t()
    n = sim.size(0)
    mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
    cos_off = float(sim[mask].mean().item()) if n > 1 else 0.0
    return {"eff_rank": eff_rank, "cos_offdiag": cos_off}


class HybridJEPAPredictor(nn.Module):
    """Lightweight training-only JEPA head operating on BioBrain-Hybrid hidden states."""

    def __init__(self, d_model: int, cfg: JEPAConfig):
        super().__init__()
        assert cfg.mode in ("infonce", "vicreg", "ema_infonce", "dual_loop"), f"Unknown JEPA mode: {cfg.mode}"
        assert cfg.tap in ("post_coda", "pre_coda"), f"Unknown JEPA tap: {cfg.tap}"
        self.cfg = cfg
        self.d_model = d_model
        self.ctx_proj = _Projector(d_model, cfg.proj_dim)
        self.tgt_proj = _Projector(d_model, cfg.proj_dim)
        self.use_ema = cfg.mode in ("ema_infonce", "dual_loop")
        if self.use_ema:
            # True I-JEPA: EMA target projector slowly tracks ctx_proj (no extra backbone pass).
            self.tgt_proj_ema: Optional[_Projector] = copy.deepcopy(self.ctx_proj)
            for p in self.tgt_proj_ema.parameters():
                p.requires_grad_(False)
        else:
            self.tgt_proj_ema = None

        self.horizon_emb = nn.Embedding(max(1, len(cfg.horizons)), cfg.proj_dim)
        nn.init.normal_(self.horizon_emb.weight, mean=0.0, std=0.02)
        self.predictor = nn.Sequential(
            nn.Linear(cfg.proj_dim, cfg.proj_dim, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.proj_dim, cfg.proj_dim, bias=False),
        )
        if cfg.mode == "dual_loop":
            self.loop_predictor: Optional[nn.Module] = nn.Sequential(
                nn.Linear(cfg.proj_dim, cfg.proj_dim, bias=False),
                nn.SiLU(),
                nn.Linear(cfg.proj_dim, cfg.proj_dim, bias=False),
            )
        else:
            self.loop_predictor = None

    @torch.no_grad()
    def update_ema(self, decay: Optional[float] = None) -> None:
        if not self.use_ema or self.tgt_proj_ema is None:
            return
        d = self.cfg.ema_decay if decay is None else float(decay)
        for p_ema, p_src in zip(self.tgt_proj_ema.parameters(), self.ctx_proj.parameters()):
            p_ema.data.mul_(d).add_(p_src.data, alpha=1.0 - d)

    def _encode_target(self, span_tgt: torch.Tensor) -> torch.Tensor:
        if self.use_ema and self.tgt_proj_ema is not None:
            with torch.no_grad():
                return self.tgt_proj_ema(span_tgt.detach())
        # Strictly detached target projector + span target so backbone cannot collapse targets.
        with torch.no_grad():
            return self.tgt_proj(span_tgt.detach())

    def _sample_pairs(
        self, h_src: torch.Tensor, h_tgt: torch.Tensor, n_anchors: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = h_src.shape
        total = B * L
        sf = h_src.reshape(total, D)
        tf = h_tgt.reshape(total, D)
        if total <= n_anchors:
            return sf, tf
        idx = torch.randperm(total, device=h_src.device)[:n_anchors]
        return sf[idx], tf[idx]

    def forward(
        self,
        h_final: torch.Tensor,
        h_pass1: Optional[torch.Tensor] = None,
        h_pre_coda: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        h_main = h_pre_coda if (self.cfg.tap == "pre_coda" and h_pre_coda is not None) else h_final
        B, T, _ = h_main.shape

        total = torch.zeros((), device=h_main.device, dtype=torch.float32)
        n_terms = 0
        top1_sum = 0.0
        span_sum = 0.0

        for hi, H in enumerate(self.cfg.horizons):
            if T <= H + 1:
                continue
            tgt_all = _build_future_span_targets(h_main, H)  # [B, T-H, D], detached
            ctx_all = h_main[:, : T - H, :]  # [B, T-H, D], grad flows!
            ctx_s, tgt_s = self._sample_pairs(ctx_all, tgt_all, self.cfg.n_anchors)

            he = self.horizon_emb.weight[hi].to(ctx_s.dtype)
            pred = self.predictor(self.ctx_proj(ctx_s) + he)
            tgt = self._encode_target(tgt_s)

            if self.cfg.mode == "vicreg":
                l_h, t1 = _vicreg_loss(pred, tgt, self.cfg.vicreg_var_w, self.cfg.vicreg_cov_w)
            else:
                l_h, t1 = _infonce_loss(pred, tgt, self.cfg.temperature)
            total = total + l_h
            span_sum += float(l_h.detach().item())
            top1_sum += t1
            n_terms += 1

        if n_terms > 0:
            total = total / float(n_terms)
            info = {
                "jepa_span_loss": span_sum / float(n_terms),
                "jepa_top1_acc": top1_sum / float(n_terms),
            }
        else:
            info = {"jepa_span_loss": 0.0, "jepa_top1_acc": 0.0}

        if self.cfg.mode == "dual_loop" and self.loop_predictor is not None and h_pass1 is not None:
            # Train Pass 1 hidden state (+ FastKAN bridge pathway) to predict stop-grad refined Pass 2 target!
            p1_s, p2_s = self._sample_pairs(h_pass1, h_main.detach(), self.cfg.n_anchors)
            pred_loop = self.loop_predictor(self.ctx_proj(p1_s))
            tgt_loop = self._encode_target(p2_s)
            l_loop, t1_loop = _infonce_loss(pred_loop, tgt_loop, self.cfg.temperature)
            total = total + self.cfg.loop_weight * l_loop
            info["jepa_loop_loss"] = float(l_loop.detach().item())
            info["jepa_loop_top1"] = t1_loop

        info["jepa_total_loss"] = float(total.detach().item())
        return total, info
