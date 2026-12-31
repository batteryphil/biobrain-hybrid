"""Unit tests for Echo-1 1B (`loop_1b`) preset: exact param count, KV cache, parity, and checkpointed grads."""

from __future__ import annotations

import pytest
import torch

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM


def test_loop_1b_preset_exact_architecture_params_and_kv():
    cfg = BioHybridConfig.from_preset("loop_1b")
    assert cfg == BioHybridConfig.from_preset("loop1b")
    assert cfg.vocab_size == 49152
    assert cfg.d_model == 2048
    assert cfg.emb_dim == 2048
    assert cfg.n_layers == 20
    assert cfg.ca3_layers == (3, 7, 11, 15, 19)
    assert cfg.n_heads_ca3 == 16
    assert cfg.kv_heads_ca3 == 4
    assert cfg.d_model // cfg.n_heads_ca3 == 128
    assert cfg.stp_heads == 48
    assert cfg.stp_dk == 32  # Exact match to BLOCK_K=32 in Triton STP kernel
    assert cfg.ffn_bio == 5376
    assert cfg.ffn_ca3 == 5376
    assert cfg.max_seq_len == 4096
    assert cfg.tied_embeddings is True
    assert cfg.loop_start == 4
    assert cfg.loop_end == 16
    assert cfg.loop_passes == 2
    assert cfg.use_kan_bridge is True
    assert cfg.bridge_rank == 384
    assert cfg.bridge_grid == 8
    assert cfg.use_attn_res is True
    assert cfg.attn_res_block_size == 4
    assert cfg.logit_softcap == 30.0

    # Verify exact parameter count and KV cache without materializing 4 GB on CPU via meta device
    with torch.device("meta"):
        m = BioHybridForCausalLM(cfg)
    p = m.count_params()
    assert 1_005_000_000 <= p["total"] <= 1_010_000_000, f"unexpected total params: {p['total']}"
    assert m.kv_cache_bytes_per_tok_bf16() == 16 * 1024  # 16.0 KB/tok BF16


def test_loop_1b_topology_parity_checkpoint_grads_and_stp_lesion():
    """Tests exact 20L (4 preamble + 12 looped x2 + 4 coda = 32 eff) topology at micro width."""
    cfg = BioHybridConfig(
        vocab_size=128,
        emb_dim=64,
        d_model=64,
        n_layers=20,
        ca3_layers=(3, 7, 11, 15, 19),
        n_heads_ca3=4,
        kv_heads_ca3=2,
        stp_heads=4,
        stp_dk=16,
        ffn_bio=128,
        ffn_ca3=128,
        max_seq_len=32,
        ce_chunk_toks=16,
        tied_embeddings=True,
        loop_start=4,
        loop_end=16,
        loop_passes=2,
        use_kan_bridge=True,
        bridge_rank=16,
        bridge_grid=8,
        use_attn_res=True,
        attn_res_block_size=4,
        logit_softcap=30.0,
    )
    torch.manual_seed(7)
    m = BioHybridForCausalLM(cfg).eval()
    with torch.no_grad():
        m.kan_bridge.up_proj.weight.normal_(0.0, 0.02)
        for ar in m.attn_res:
            ar.query.normal_(0.0, 0.1)
            ar.mix_gate.fill_(0.5)

    ids = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        logits_full = m(ids)
        cache = m.init_cache(2, device=ids.device, dtype=torch.float32)
        logits_step = torch.cat([m.forward_step(ids[:, t : t + 1], cache) for t in range(10)], dim=1)
        assert (logits_full - logits_step).abs().max().item() < 1e-3

        logits_lesion = m(ids, zero_stp=True)
        assert (logits_full - logits_lesion).abs().max().item() > 1e-4

    # Check checkpoint_mode="pass0" backward pass produces finite grads across all parameters
    m.train()
    y = torch.randint(0, 128, (2, 10))
    h_final, pass_h = m.forward_hidden(ids, return_pass_hiddens=True, checkpoint_mode="pass0")
    assert len(pass_h) == 2
    loss_p2 = m._chunked_ce(h_final.reshape(-1, cfg.emb_dim), y.reshape(-1))
    loss_p1 = m._chunked_ce(m.norm_f(pass_h[0].reshape(-1, cfg.d_model)), y.reshape(-1))
    loss = 0.85 * loss_p2 + 0.15 * loss_p1
    loss.backward()
    assert m.kan_bridge.up_proj.weight.grad is not None
    assert m.kan_bridge.up_proj.weight.grad.abs().sum().item() > 0.0
    assert m.attn_res[-1].mix_gate.grad is not None
    for name, param in m.named_parameters():
        if name.startswith("attn_res.0."):
            continue  # Block 0 has no prior block history to attend over
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"
