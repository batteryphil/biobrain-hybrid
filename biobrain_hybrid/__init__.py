"""BioBrain-Hybrid: 3:1 O(1) STP + Dual-Timescale Scan + CA3 Attention Language Model."""

from .kernels import (
    fused_dual_exp_scan,
    fused_gamma_6tick,
    fused_point_lif_2tick,
    fused_stp_memory,
    fused_swiglu,
    verify_and_bench_kernels,
)
from .echo2 import Echo2Cache, Echo2Config, Echo2ForCausalLM, Echo2StaticDecoder
from .jepa import HybridJEPAPredictor, JEPAConfig, representation_metrics
from .live_weights import BioBrainLiveSession, exact_mcnemar_p
from .loop_bridge import BlockAttnRes, FastKANRecurrenceBridge
from .modeling import BioHybridCache, BioHybridConfig, BioHybridForCausalLM
from .vanilla_transformer import (
    VanillaTransformerCache,
    VanillaTransformerConfig,
    VanillaTransformerForCausalLM,
)

__version__ = "0.2.0"
__all__ = [
    "BioHybridCache",
    "BioHybridConfig",
    "BioHybridForCausalLM",
    "BioBrainLiveSession",
    "BlockAttnRes",
    "Echo2Cache",
    "Echo2Config",
    "Echo2ForCausalLM",
    "Echo2StaticDecoder",
    "FastKANRecurrenceBridge",
    "HybridJEPAPredictor",
    "JEPAConfig",
    "VanillaTransformerCache",
    "VanillaTransformerConfig",
    "VanillaTransformerForCausalLM",
    "exact_mcnemar_p",
    "fused_dual_exp_scan",
    "fused_gamma_6tick",
    "fused_point_lif_2tick",
    "fused_stp_memory",
    "fused_swiglu",
    "representation_metrics",
    "verify_and_bench_kernels",
]
