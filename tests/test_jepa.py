"""Pure-CPU unit tests for HybridJEPAPredictor (all 4 modes, causality, EMA, loop grads)."""

from __future__ import annotations

import pytest
import torch

from biobrain_hybrid import (
    BioHybridConfig,
    BioHybridForCausalLM,
    HybridJEPAPredictor,
    JEPAConfig,
    representation_metrics,
)
from biobrain_hybrid.jepa import _build_future_span_targets


def test_causal_future_span_targets_exact():
    torch.manual_seed(0)
    h = torch.randn(2, 10, 4)
    tgt = _build_future_span_targets(h, horizon=3)
    assert tgt.shape == (2, 7, 4)
    for t in range(7):
        expected = h[:, t + 1 : t + 4, :].mean(dim=1)
        assert torch.allclose(tgt[:, t, :], expected, atol=1e-6)


@pytest.mark.parametrize("mode", ["infonce", "vicreg", "ema_infonce", "dual_loop"])
@pytest.mark.parametrize("tap", ["post_coda", "pre_coda"])
def test_jepa_modes_grads_and_no_target_leak(mode: str, tap: str):
    torch.manual_seed(3)
    jcfg = JEPAConfig(mode=mode, horizons=(2, 4), proj_dim=32, n_anchors=32, tap=tap)
    jepa = HybridJEPAPredictor(d_model=64, cfg=jcfg)

    h_final = torch.randn(2, 12, 64, requires_grad=True)
    h_p1 = torch.randn(2, 12, 64, requires_grad=True)
    h_p2 = torch.randn(2, 12, 64, requires_grad=True)

    loss, info = jepa(h_final, h_pass1=h_p1, h_pre_coda=h_p2)
    assert torch.isfinite(loss)
    assert 0.0 <= info["jepa_top1_acc"] <= 1.0
    loss.backward()

    if tap == "pre_coda":
        assert h_p2.grad is not None and h_p2.grad.abs().sum().item() > 0.0
        assert h_final.grad is None
    else:
        assert h_final.grad is not None and h_final.grad.abs().sum().item() > 0.0

    if mode == "dual_loop":
        assert h_p1.grad is not None and h_p1.grad.abs().sum().item() > 0.0
        assert "jepa_loop_loss" in info

    # Target projector must receive NO gradients (detached / EMA target stop-grad).
    for p in jepa.tgt_proj.parameters():
        assert p.grad is None or p.grad.abs().sum().item() == 0.0

    if jepa.use_ema:
        before = jepa.tgt_proj_ema.proj.weight.detach().clone()
        with torch.no_grad():
            jepa.ctx_proj.proj.weight.add_(0.5)
        jepa.update_ema(decay=0.5)
        assert not torch.allclose(before, jepa.tgt_proj_ema.proj.weight)


def test_jepa_dual_loop_trains_kan_bridge_and_rank_metric():
    cfg = BioHybridConfig(
        vocab_size=96,
        emb_dim=64,
        d_model=64,
        n_layers=8,
        ca3_layers=(3, 7),
        n_heads_ca3=4,
        kv_heads_ca3=2,
        stp_heads=4,
        stp_dk=16,
        ffn_bio=128,
        ffn_ca3=128,
        max_seq_len=32,
        ce_chunk_toks=16,
        loop_start=2,
        loop_end=6,
        loop_passes=2,
        use_kan_bridge=True,
        bridge_rank=16,
        bridge_grid=8,
        use_attn_res=True,
        attn_res_block_size=2,
        logit_softcap=30.0,
    )
    torch.manual_seed(5)
    m = BioHybridForCausalLM(cfg).train()
    jepa = HybridJEPAPredictor(64, JEPAConfig(mode="dual_loop", horizons=(2, 4), proj_dim=32, n_anchors=16, tap="pre_coda"))
    x = torch.randint(0, 96, (2, 12))
    h_final, pass_h = m.forward_hidden(x, return_pass_hiddens=True)
    loss, info = jepa(h_final, h_pass1=pass_h[0], h_pre_coda=pass_h[-1])
    assert torch.isfinite(loss)
    loss.backward()
    assert m.kan_bridge.up_proj.weight.grad is not None
    # Note: zero-init up_proj gets gradient from upstream Pass-2 -> Pass-1 loss.
    assert m.kan_bridge.up_proj.weight.grad.abs().sum().item() > 0.0

    rep = representation_metrics(h_final)
    assert rep["eff_rank"] > 1.0
    assert -1.0 <= rep["cos_offdiag"] <= 1.0
