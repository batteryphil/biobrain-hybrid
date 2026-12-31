import pytest
import torch

from biobrain_hybrid.kernels import (
    chunked_dual_exp_scan,
    chunked_stp_memory,
    ref_dual_exp_scan,
    ref_stp_memory,
)
from biobrain_hybrid.modeling import BioHybridConfig, BioHybridForCausalLM


def _tiny_loop_cfg() -> BioHybridConfig:
    return BioHybridConfig(
        vocab_size=256,
        emb_dim=64,
        d_model=64,
        n_layers=8,
        ca3_layers=(3, 7),
        n_heads_ca3=4,
        kv_heads_ca3=2,
        stp_heads=2,
        stp_dk=32,
        ffn_bio=128,
        ffn_ca3=128,
        max_seq_len=128,
        tied_embeddings=True,
        loop_start=2,
        loop_end=6,
        loop_passes=2,
        use_kan_bridge=True,
        bridge_rank=16,
        bridge_grid=4,
        use_attn_res=True,
        attn_res_block_size=2,
        logit_softcap=30.0,
        ce_chunk_toks=16,
    )


@pytest.mark.parametrize("T", [32, 64, 100, 256])
def test_chunked_stp_memory_parity_fwd_bwd(T: int):
    torch.manual_seed(42 + T)
    B, H, K = 2, 4, 32
    q_r = torch.randn(B, H, T, K, dtype=torch.float32, requires_grad=True)
    k_r = torch.randn(B, H, T, K, dtype=torch.float32, requires_grad=True)
    v_r = torch.randn(B, H, T, K, dtype=torch.float32, requires_grad=True)
    a_r = (0.72 + 0.265 * torch.sigmoid(torch.linspace(0.2, 2.3, H))).detach().clone().requires_grad_(True)

    y_r = ref_stp_memory(q_r, k_r, v_r, a_r)
    gy = torch.randn_like(y_r)
    (y_r * gy).sum().backward()

    q_c, k_c, v_c, a_c = [t.detach().clone().requires_grad_(True) for t in (q_r, k_r, v_r, a_r)]
    y_c = chunked_stp_memory(q_c, k_c, v_c, a_c, chunk_size=64)
    (y_c * gy).sum().backward()

    assert torch.isfinite(y_c).all()
    assert (y_c - y_r).abs().max().item() < 1e-4
    for name, gr, gc in [
        ("dq", q_r.grad, q_c.grad),
        ("dk", k_r.grad, k_c.grad),
        ("dv", v_r.grad, v_c.grad),
        ("da", a_r.grad, a_c.grad),
    ]:
        assert gc is not None and torch.isfinite(gc).all(), f"{name} non-finite"
        torch.testing.assert_close(gc, gr, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("T", [32, 64, 100, 256])
def test_chunked_dual_exp_scan_parity_fwd_bwd(T: int):
    torch.manual_seed(99 + T)
    B, D = 2, 48
    x_r = torch.randn(B, T, D, dtype=torch.float32, requires_grad=True)
    af_r = (0.35 + 0.50 * torch.rand(D)).detach().clone().requires_grad_(True)
    as_r = (0.85 + 0.142 * torch.rand(D)).detach().clone().requires_grad_(True)

    hf_r, hs_r = ref_dual_exp_scan(x_r, af_r, as_r)
    ghf, ghs = torch.randn_like(hf_r), torch.randn_like(hs_r)
    ((hf_r * ghf) + (hs_r * ghs)).sum().backward()

    x_c, af_c, as_c = [t.detach().clone().requires_grad_(True) for t in (x_r, af_r, as_r)]
    hf_c, hs_c = chunked_dual_exp_scan(x_c, af_c, as_c, chunk_size=64)
    ((hf_c * ghf) + (hs_c * ghs)).sum().backward()

    assert torch.isfinite(hf_c).all() and torch.isfinite(hs_c).all()
    assert (hf_c - hf_r).abs().max().item() < 1e-4
    assert (hs_c - hs_r).abs().max().item() < 1e-4
    for name, gr, gc in [
        ("dx", x_r.grad, x_c.grad),
        ("daf", af_r.grad, af_c.grad),
        ("das", as_r.grad, as_c.grad),
    ]:
        assert gc is not None and torch.isfinite(gc).all(), f"{name} non-finite"
        torch.testing.assert_close(gc, gr, atol=1e-4, rtol=1e-4)


def test_checkpointed_chunked_ce_parity():
    torch.manual_seed(7)
    cfg = _tiny_loop_cfg()
    model = BioHybridForCausalLM(cfg).train()
    n_toks = 48  # > ce_chunk_toks=16 -> triggers per-chunk checkpointing
    h_ref = torch.randn(n_toks, cfg.emb_dim, requires_grad=True)
    y = torch.randint(0, cfg.vocab_size, (n_toks,))

    # Uncheckpointed reference
    loss_sum = torch.zeros((), dtype=torch.float32)
    sc = cfg.logit_softcap
    for s in range(0, n_toks, cfg.ce_chunk_toks):
        e = min(s + cfg.ce_chunk_toks, n_toks)
        logits_c = torch.nn.functional.linear(h_ref[s:e], model.emb.weight)
        if sc > 0.0:
            logits_c = torch.tanh(logits_c * (1.0 / sc)) * sc
        loss_sum = loss_sum + torch.nn.functional.cross_entropy(logits_c.float(), y[s:e], reduction="sum")
    loss_ref = loss_sum / float(n_toks)
    loss_ref.backward()
    g_h_ref = h_ref.grad.detach().clone()
    g_w_ref = model.emb.weight.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    h_ckpt = h_ref.detach().clone().requires_grad_(True)
    loss_ckpt = model._chunked_ce(h_ckpt, y)
    loss_ckpt.backward()

    assert abs(loss_ckpt.item() - loss_ref.item()) < 1e-5
    assert (h_ckpt.grad - g_h_ref).abs().max().item() < 1e-5
    assert (model.emb.weight.grad - g_w_ref).abs().max().item() < 1e-5


def test_checkpoint_mode_every2_parity():
    torch.manual_seed(13)
    cfg = _tiny_loop_cfg()
    ids = torch.randint(0, cfg.vocab_size, (2, 24))
    targets = torch.randint(0, cfg.vocab_size, (2, 24))

    def _run(mode: str):
        m = BioHybridForCausalLM(cfg).train()
        m.load_state_dict(base_sd, strict=True)
        loss = m.chunked_loss(ids, targets, checkpoint_mode=mode)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        return loss.item(), grads

    base_sd = {k: v.detach().clone() for k, v in BioHybridForCausalLM(cfg).state_dict().items()}
    l_none, g_none = _run("none")
    l_every2, g_every2 = _run("every2")
    l_block, g_block = _run("block")

    assert set(g_every2.keys()) == set(g_none.keys()) == set(g_block.keys())
    assert abs(l_every2 - l_none) < 1e-5
    assert abs(l_every2 - l_block) < 1e-5
    for name in g_none:
        assert torch.isfinite(g_every2[name]).all(), f"{name} non-finite"
        assert (g_every2[name] - g_none[name]).abs().max().item() < 1e-5, f"{name} vs none"
        assert (g_every2[name] - g_block[name]).abs().max().item() < 1e-5, f"{name} vs block"
