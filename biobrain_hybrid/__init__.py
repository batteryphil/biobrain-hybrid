"""BioBrain-Hybrid: 3:1 O(1) STP + Dual-Timescale Scan + CA3 Attention Language Model."""

from .kernels import (
    fused_dual_exp_scan,
    fused_gamma_6tick,
    fused_point_lif_2tick,
    fused_stp_memory,
    fused_swiglu,
    verify_and_bench_kernels,
)
from .jepa import HybridJEPAPredictor, JEPAConfig, representation_metrics
from .loop_bridge import BlockAttnRes, FastKANRecurrenceBridge
from .modeling import BioHybridCache, BioHybridConfig, BioHybridForCausalLM

__version__ = "0.2.0"
__all__ = [
    "BioHybridCache",
    "BioHybridConfig",
    "BioHybridForCausalLM",
    "BlockAttnRes",
    "FastKANRecurrenceBridge",
    "HybridJEPAPredictor",
    "JEPAConfig",
    "fused_dual_exp_scan",
    "fused_gamma_6tick",
    "fused_point_lif_2tick",
    "fused_stp_memory",
    "fused_swiglu",
    "representation_metrics",
    "verify_and_bench_kernels",
]
