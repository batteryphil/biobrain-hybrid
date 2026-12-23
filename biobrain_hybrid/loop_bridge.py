"""Loop recurrence modules for BioBrain-Hybrid: FastKAN bridge and BlockAttnRes."""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RMSNorm(nn.Module):
    """Numerically stable RMSNorm."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (x.shape[-1],), w, self.eps)
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x.float() * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(x.dtype)


class RadialBasisFunction(nn.Module):
    """Gaussian Radial Basis Function (RBF) basis for FastKAN splines."""

    def __init__(self, num_features: int, grid_size: int = 8, grid_range: tuple[float, float] = (-1.0, 1.0)):
        super().__init__()
        self.num_features = num_features
        self.grid_size = grid_size
        grid = torch.linspace(grid_range[0], grid_range[1], grid_size).unsqueeze(0).repeat(num_features, 1)
        self.register_buffer("grid", grid, persistent=False)
        h = (grid_range[1] - grid_range[0]) / max(1, grid_size - 1)
        self.inv_denominator = 1.0 / (h * h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.grid
        if grid.device != x.device or grid.dtype != x.dtype:
            grid = grid.to(device=x.device, dtype=x.dtype)
        diff = x.unsqueeze(-1) - grid
        return torch.exp(-(diff * diff) * self.inv_denominator)


class FastKANLayer(nn.Module):
    """Fast Kolmogorov-Arnold Network layer (Gaussian RBF splines + SiLU base path)."""

    def __init__(self, in_features: int, out_features: int, grid_size: int = 8, use_base_act: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.use_base_act = use_base_act

        if use_base_act:
            self.base_weight = nn.Parameter(torch.randn(out_features, in_features) / math.sqrt(in_features))
        self.rbf = RadialBasisFunction(in_features, grid_size=grid_size)
        self.spline_weight = nn.Parameter(
            torch.randn(out_features, in_features * grid_size) / math.sqrt(in_features * grid_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = torch.tanh(x)
        rbf_acts = self.rbf(x_norm)
        rbf_flat = rbf_acts.reshape(*rbf_acts.shape[:-2], self.in_features * self.grid_size)
        out_spline = F.linear(rbf_flat.to(self.spline_weight.dtype), self.spline_weight).to(x.dtype)
        if self.use_base_act:
            out_base = F.linear(F.silu(x).to(self.base_weight.dtype), self.base_weight).to(x.dtype)
            return out_base + out_spline
        return out_spline


class FastKANRecurrenceBridge(nn.Module):
    """Zero-init low-rank FastKAN bridge steering transitions between looped core passes.

    Maps: h -> RMSNorm -> down_proj(R) + pass_emb(pass_idx) -> FastKAN(R->R) -> zero-init up_proj(D) * alpha.
    At initialization (up_proj.weight == 0), forward(h, pass_idx) == h identically.
    """

    def __init__(
        self,
        d_model: int,
        bottleneck_rank: int = 256,
        grid_size: int = 8,
        num_loop_passes: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.bottleneck_rank = bottleneck_rank
        self.num_loop_passes = num_loop_passes

        self.norm = _RMSNorm(d_model)
        self.down_proj = nn.Linear(d_model, bottleneck_rank, bias=False)
        self.pass_embedding = nn.Embedding(max(1, num_loop_passes), bottleneck_rank)
        nn.init.normal_(self.pass_embedding.weight, mean=0.0, std=0.02)
        self.kan = FastKANLayer(bottleneck_rank, bottleneck_rank, grid_size=grid_size, use_base_act=True)
        self.up_proj = nn.Linear(bottleneck_rank, d_model, bias=False)
        nn.init.zeros_(self.up_proj.weight)
        self.alpha = nn.Parameter(torch.ones(1))

    def delta(self, h: torch.Tensor, pass_idx: int) -> torch.Tensor:
        h_n = self.norm(h)
        z = F.linear(h_n.to(self.down_proj.weight.dtype), self.down_proj.weight).to(h.dtype)
        z = z + self.pass_embedding.weight[pass_idx].to(h.dtype)
        z_kan = self.kan(z)
        d = F.linear(z_kan.to(self.up_proj.weight.dtype), self.up_proj.weight).to(h.dtype)
        return d * self.alpha.to(h.dtype)

    def forward(self, h: torch.Tensor, pass_idx: int) -> torch.Tensor:
        return h + self.delta(h, pass_idx)


class BlockAttnRes(nn.Module):
    """Lightweight Inkling-inspired block-boundary attention residual mixer.

    Mixes accumulated 4-layer block boundary states ``bs`` using a learned query vector
    over RMS-normalized block outputs. At init, ``q == 0`` and ``latest_bias`` strongly
    favors the newest state while keeping gradients flowing to all prior block states.
    """

    def __init__(self, d_model: int, max_blocks: int = 16, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.max_blocks = max_blocks
        self.eps = eps
        self.query = nn.Parameter(torch.zeros(d_model))
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.latest_bias = nn.Parameter(torch.tensor(2.0))
        self.mix_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, current: torch.Tensor, prev_blocks: List[torch.Tensor]) -> torch.Tensor:
        if not prev_blocks:
            return current
        # Vectorized fused-stack attention over block boundary states (minimal kernel launches).
        stacked = torch.stack(prev_blocks + [current], dim=0)  # [K, B, T, D]
        k = stacked.size(0)
        q = (self.query * self.norm_w).to(current.dtype) * (1.0 / math.sqrt(self.d_model))
        if hasattr(F, "rms_norm"):
            sn = F.rms_norm(stacked, (self.d_model,), None, self.eps)
        else:
            sn = stacked * torch.rsqrt(stacked.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(stacked.dtype)
        dots = (sn * q).sum(dim=-1).float()  # [K, B, T]
        dots[-1] = dots[-1] + self.latest_bias.float()
        attn = F.softmax(dots, dim=0).to(stacked.dtype).unsqueeze(-1)  # [K, B, T, 1]
        mixed = (attn * stacked).sum(dim=0)
        g = torch.sigmoid(self.mix_gate).to(current.dtype)
        return current * (1.0 - g) + mixed * g
