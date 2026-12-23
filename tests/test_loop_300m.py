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
