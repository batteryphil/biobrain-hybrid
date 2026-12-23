"""Tests for BioBrain-Hybrid Loop-300M (FastKAN bridge, BlockAttnRes, per-pass KV/STP cache)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM, FastKANRecurrenceBridge


def test_loop_150m_preset_params_and_kv():
    cfg = BioHybridConfig.from_preset("loop_150m")
    assert cfg.loop_start == 4
    assert cfg.loop_end == 12
    assert cfg.loop_passes == 2
    m = BioHybridForCausalLM(cfg)
    p = m.count_params()
    assert 147_000_000 <= p["total"] <= 151_000_000, f"unexpected total params: {p['total']}"
    assert m.kv_cache_bytes_per_tok_bf16() == 6 * 1024  # 6.00 KB/tok for 2-pass loop


def test_loop_300m_preset_params_and_kv():
    cfg = BioHybridConfig.from_preset("loop_300m")
    assert cfg.loop_start == 4
    assert cfg.loop_end == 12
    assert cfg.loop_passes == 3
    m = BioHybridForCausalLM(cfg)
    p = m.count_params()
    assert 290_000_000 <= p["total"] <= 294_000_000, f"unexpected total params: {p['total']}"
    assert m.kv_cache_bytes_per_tok_bf16() == 12 * 1024  # 12.0 KB/tok for 3-pass loop


def test_kan_bridge_zero_init_identity():
    torch.manual_seed(0)
    b = FastKANRecurrenceBridge(d_model=64, bottleneck_rank=16, grid_size=8, num_loop_passes=3)
    x = torch.randn(2, 8, 64)
    for p in range(3):
        out = b(x, pass_idx=p)
        assert torch.allclose(out, x, atol=0.0)


def test_loop_forward_vs_step_exact_parity():
    cfg = BioHybridConfig(
        vocab_size=128,
        emb_dim=64,
        d_model=64,
        n_layers=8,
        ca3_layers=(1, 3, 5, 7),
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
        loop_passes=3,
        use_kan_bridge=True,
        bridge_rank=16,
        bridge_grid=8,
        use_attn_res=True,
        attn_res_block_size=2,
        logit_softcap=30.0,
    )
    torch.manual_seed(42)
    m = BioHybridForCausalLM(cfg).eval()
    # Non-zero bridge up_proj so pass steering is exercised!
    with torch.no_grad():
        m.kan_bridge.up_proj.weight.normal_(0.0, 0.02)
        for ar in m.attn_res:
            ar.query.normal_(0.0, 0.1)
            ar.mix_gate.fill_(0.5)

    ids = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        logits_full = m(ids)
        cache = m.init_cache(2, device=ids.device, dtype=torch.float32)
        step_logits = [m.forward_step(ids[:, t : t + 1], cache) for t in range(12)]
        logits_cached = torch.cat(step_logits, dim=1)
        max_diff = (logits_full - logits_cached).abs().max().item()
        assert max_diff < 1e-3, f"loop forward/step parity mismatch: max_diff={max_diff}"

        g_ref = m.generate(ids[:1, :4], max_new_tokens=6, temperature=0.0, eos_token_id=None, use_cache=False)
        g_cac = m.generate(ids[:1, :4], max_new_tokens=6, temperature=0.0, eos_token_id=None, use_cache=True)
        assert torch.equal(g_ref, g_cac)


@pytest.mark.parametrize("ckpt_mode", ["none", "pass", "pass0", "pass01", "block"])
def test_loop_multipass_loss_and_grads(ckpt_mode: str):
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
        loop_passes=3,
        use_kan_bridge=True,
        bridge_rank=16,
        bridge_grid=8,
        use_attn_res=True,
        attn_res_block_size=2,
        logit_softcap=30.0,
    )
    torch.manual_seed(1)
    m = BioHybridForCausalLM(cfg).train()
    x = torch.randint(0, 96, (2, 12))
    y = torch.randint(0, 96, (2, 12))
    loss, info = m.chunked_multipass_loss(x, y, pass_weights=(0.15, 0.25, 0.60), aux_subsample=0.5, checkpoint_mode=ckpt_mode)
    assert set(info.keys()) == {"p1", "p2", "p3"}
    assert torch.isfinite(loss)
    loss.backward()
    assert m.kan_bridge.up_proj.weight.grad is not None
    assert m.kan_bridge.up_proj.weight.grad.abs().sum().item() > 0.0
    assert m.attn_res[-1].mix_gate.grad is not None


def test_primal_export_bf16_strict_load():
    from biobrain_hybrid.primal_ops import convert_to_primal_p3, export_bf16_state_dict

    cfg = BioHybridConfig(
        vocab_size=96, emb_dim=64, d_model=64, n_layers=8, ca3_layers=(3, 7),
        n_heads_ca3=4, kv_heads_ca3=2, stp_heads=4, stp_dk=16, ffn_bio=128, ffn_ca3=128,
        max_seq_len=32, ce_chunk_toks=16, loop_start=2, loop_end=6, loop_passes=2,
        use_kan_bridge=True, bridge_rank=16, bridge_grid=8, use_attn_res=True,
        attn_res_block_size=2, logit_softcap=30.0,
    )
    torch.manual_seed(0)
    m = BioHybridForCausalLM(cfg).eval()
    convert_to_primal_p3(m, fp8_scope="none", single_pass_vote=False, cache_loop_dequant=True)
    sd = export_bf16_state_dict(m)
    m2 = BioHybridForCausalLM(cfg).eval()
    m2.load_state_dict(sd, strict=True)
    x = torch.randint(0, 96, (1, 8))
    with torch.no_grad():
        assert torch.isfinite(m2(x)).all()


def test_rebalance_rails_ignores_bimodal_and_halves_votes_when_saturated():
    from biobrain_hybrid.primal_ops import PrimeP3Linear

    # 1. Normal bimodal occupancy (50% on outer bins 0/7) must NOT trigger rebalance.
    lin = PrimeP3Linear(in_features=32, out_features=2, bias=False, init_std=0.02)
    with torch.no_grad():
        lin.q_idx.fill_(3)
        lin.q_idx[:, :8] = 0
        lin.q_idx[:, 8:16] = 7  # 16/32 = 50%
        lin.vote_buf.fill_(9)
        orig_unit = lin.d_scale_unit.clone()
        orig_q = lin.q_idx.clone()
        orig_vb = lin.vote_buf.clone()
        rebal = lin.rebalance_rails()
        assert rebal == 0
        assert torch.equal(lin.d_scale_unit, orig_unit)
        assert torch.equal(lin.q_idx, orig_q)
        assert torch.equal(lin.vote_buf, orig_vb)

    # 2. Saturated group (>=75% on bins 0/7) must trigger, pull 7->6 & 0->1, scale 1.30x,
    #    and halve vote_buf symmetrically toward zero instead of wiping to 0.
    with torch.no_grad():
        lin.q_idx.fill_(3)
        lin.q_idx[0, :12] = 0
        lin.q_idx[0, 12:24] = 7  # row 0: 24/32 = 75% (triggers)
        lin.q_idx[1, :10] = 0
        lin.q_idx[1, 10:20] = 7  # row 1: 20/32 = 62.5% (untouched)
        lin.vote_buf[0, :12] = -9
        lin.vote_buf[0, 12:] = 10
        lin.vote_buf[1].fill_(7)
        orig_unit = lin.d_scale_unit.clone()
        rebal = lin.rebalance_rails()
        assert rebal == 1
        assert (lin.q_idx[0, :12] == 1).all()
        assert (lin.q_idx[0, 12:24] == 6).all()
        assert (lin.q_idx[0, 24:] == 3).all()
        assert torch.allclose(lin.d_scale_unit[0], orig_unit[0] * 1.30, rtol=1e-5, atol=1e-7)
        assert torch.allclose(lin.d_scale_unit[1], orig_unit[1], rtol=0.0, atol=0.0)
        assert (lin.vote_buf[0, :12] == -4).all()
        assert (lin.vote_buf[0, 12:] == 5).all()
        assert (lin.vote_buf[1] == 7).all()


def test_primal_wsd_vote_gain_schedule():
    from biobrain_hybrid.primal_ops import PrimalLoopOptimizer

    m = torch.nn.Linear(32, 32, bias=False)
    opt = PrimalLoopOptimizer(
        m,
        primal_layers=[],
        lr_max=1.5e-3,
        lr_min=1.5e-4,
        vote_gain_max=1.0,
        vote_gain_min=0.60,
        vg_decay_start_frac=0.75,
        warmup_steps=100,
        total_steps=1100,  # 1000 post-warmup steps
    )
    _, vg_50 = opt._schedule(100 + 500)
    _, vg_75 = opt._schedule(100 + 750)
    _, vg_875 = opt._schedule(100 + 875)
    lr_end, vg_end = opt._schedule(100 + 1000)
    assert vg_50 == pytest.approx(1.0)
    assert vg_75 == pytest.approx(1.0)
    assert vg_875 == pytest.approx(0.80, abs=1e-4)
    assert vg_end == pytest.approx(0.60)
    assert lr_end == pytest.approx(1.5e-4)


def test_fp32_master_weights_avoid_bf16_norm_freeze():
    from biobrain_hybrid.primal_ops import PrimalLoopOptimizer, convert_to_primal_p3, export_bf16_state_dict

    cfg = BioHybridConfig(
        vocab_size=96, emb_dim=64, d_model=64, n_layers=8, ca3_layers=(3, 7),
        n_heads_ca3=4, kv_heads_ca3=2, stp_heads=4, stp_dk=16, ffn_bio=128, ffn_ca3=128,
        max_seq_len=32, ce_chunk_toks=16, loop_start=2, loop_end=6, loop_passes=2,
        use_kan_bridge=True, bridge_rank=16, bridge_grid=8, use_attn_res=True,
        attn_res_block_size=2, logit_softcap=30.0,
    )
    torch.manual_seed(0)
    m = BioHybridForCausalLM(cfg).float().train()
    pl = convert_to_primal_p3(m, fp8_scope="none", single_pass_vote=False, cache_loop_dequant=True)
    assert m.emb.weight.dtype == torch.float32
    assert m.norm_f.weight.dtype == torch.float32
    assert m.kan_bridge.alpha.dtype == torch.float32
    assert pl[0].d_mul.dtype == torch.float32

    opt_p = PrimalLoopOptimizer(m, primal_layers=[], lr_max=1.5e-3, lr_min=1.5e-4, warmup_steps=1, total_steps=10)
    # Simulate non-zero gradient on norm_f.weight and confirm step moves it past BF16 half-ULP (0.00391).
    m.norm_f.weight.grad = torch.ones_like(m.norm_f.weight) * 0.1
    opt_p.step(return_flip_pct=False)
    assert not torch.equal(m.norm_f.weight, torch.ones_like(m.norm_f.weight))
    assert (m.norm_f.weight - 1.0).abs().mean().item() > 1e-4

    sd_bf16 = export_bf16_state_dict(m)
    assert sd_bf16["emb.weight"].dtype == torch.bfloat16
    assert sd_bf16["norm_f.weight"].dtype == torch.bfloat16
    m2 = BioHybridForCausalLM(cfg).eval()
    m2.load_state_dict(sd_bf16, strict=True)
