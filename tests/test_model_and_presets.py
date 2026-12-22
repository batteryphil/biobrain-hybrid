"""Pure-CPU tests for BioBrain-Hybrid presets, exact checkpoint loading, and math parity."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM


def test_50m_exact_param_count_and_kv_ratio():
    cfg = BioHybridConfig.from_preset("50m")
    m = BioHybridForCausalLM(cfg)
    p = m.count_params()
    assert p["total"] == 50_369_304
    assert p["body"] == 37_491_480
    assert p["vocab"] == 12_877_824

    full_attn_kv = 2 * cfg.n_layers * cfg.d_model * 2
    hybrid_kv = m.kv_cache_bytes_per_tok_bf16()
    assert hybrid_kv == 6912  # 6.75 KB/tok
    assert full_attn_kv / hybrid_kv == pytest.approx(4.0)


@pytest.mark.parametrize("preset", ["150m", "350m", "7b"])
def test_scaling_presets_kv_advantage(preset: str):
    cfg = BioHybridConfig.from_preset(preset)
    kv_h = cfg.kv_heads_ca3 if cfg.kv_heads_ca3 is not None else cfg.n_heads_ca3
    head_dim = cfg.d_model // cfg.n_heads_ca3
    hybrid_kv = 2 * len(cfg.ca3_layers) * kv_h * head_dim * 2
    full_mha_kv = 2 * cfg.n_layers * cfg.d_model * 2
    assert full_mha_kv / hybrid_kv >= 4.0


def test_tiny_forward_chunked_loss_and_stp_lesion():
    cfg = BioHybridConfig(
        vocab_size=128,
        emb_dim=32,
        d_model=64,
        n_layers=4,
        ca3_layers=(3,),
        n_heads_ca3=4,
        stp_heads=4,
        stp_dk=16,
        ffn_bio=96,
        ffn_ca3=96,
        max_seq_len=64,
        ce_chunk_toks=16,
    )
    torch.manual_seed(0)
    m = BioHybridForCausalLM(cfg)
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))

    logits = m(x)
    loss_std = F.cross_entropy(logits.reshape(-1, 128), y.reshape(-1))
    loss_chk = m.chunked_loss(x, y)
    assert torch.allclose(loss_std, loss_chk, atol=1e-5)

    logits_les = m(x, zero_stp=True)
    assert (logits - logits_les).abs().max().item() > 1e-4

    gen = m.generate(x[:1, :4], max_new_tokens=6, temperature=0.0, eos_token_id=None)
    assert gen.shape == (1, 10)


def test_strict_checkpoint_load_if_present():
    ckpt = os.environ.get("BIOHYBRID_TEST_CKPT", "")
    if not ckpt or not Path(ckpt).exists():
        pytest.skip("Set BIOHYBRID_TEST_CKPT to verify exact weight loading.")
    cfg = BioHybridConfig.from_preset("50m")
    m = BioHybridForCausalLM(cfg)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    m.load_state_dict(sd, strict=True)
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    out = m.generate(x, max_new_tokens=8, temperature=0.0)
    assert out.size(1) >= 5


def test_o1_cache_exact_parity():
    cfg = BioHybridConfig(
        vocab_size=128,
        emb_dim=32,
        d_model=64,
        n_layers=4,
        ca3_layers=(3,),
        n_heads_ca3=4,
        kv_heads_ca3=2,
        stp_heads=4,
        stp_dk=16,
        ffn_bio=96,
        ffn_ca3=96,
        max_seq_len=32,
        ce_chunk_toks=16,
    )
    torch.manual_seed(7)
    m = BioHybridForCausalLM(cfg).eval()
    ids = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        logits_full = m(ids)
        cache = m.init_cache(2, device=ids.device, dtype=torch.float32)
        step_logits = [m.forward_step(ids[:, t : t + 1], cache) for t in range(16)]
        logits_cached = torch.cat(step_logits, dim=1)
        assert torch.allclose(logits_full, logits_cached, atol=1e-4), (
            f"max diff = {(logits_full - logits_cached).abs().max().item()}"
        )
        g_ref = m.generate(ids[:1, :6], max_new_tokens=10, temperature=0.0, eos_token_id=None, use_cache=False)
        g_cac = m.generate(ids[:1, :6], max_new_tokens=10, temperature=0.0, eos_token_id=None, use_cache=True)
        assert torch.equal(g_ref, g_cac)
