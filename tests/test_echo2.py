"""CPU unit tests & exact prefill/decode parity for Echo-2 (Etz Chaim)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biobrain_hybrid import Echo2Config, Echo2ForCausalLM, Echo2StaticDecoder


def test_echo2_presets_params_and_kv() -> None:
    m150 = Echo2ForCausalLM(Echo2Config.from_preset("etz_150m"))
    p150 = m150.count_params()["total"] / 1e6
    kv150 = m150.kv_cache_bytes_per_tok_bf16() / 1024.0
    assert 145.0 <= p150 <= 155.0, f"etz_150m params out of band: {p150:.2f}M"
    assert abs(kv150 - 5.0) < 1e-6, f"etz_150m kv expected 5.0 KB/tok, got {kv150}"

    c1b = Echo2Config.from_preset("etz_1b")
    m1b = Echo2ForCausalLM(c1b)
    p1b = m1b.count_params()["total"] / 1e6
    kv1b = m1b.kv_cache_bytes_per_tok_bf16() / 1024.0
    assert 960.0 <= p1b <= 1050.0, f"etz_1b params out of band: {p1b:.2f}M"
    assert abs(kv1b - 10.0) < 1e-6, f"etz_1b kv expected 10.0 KB/tok, got {kv1b}"


def test_echo2_22_paths_and_grad_flow() -> None:
    torch.manual_seed(0)
    cfg = Echo2Config.from_preset("etz_tiny")
    m = Echo2ForCausalLM(cfg).train()
    pw = m.path_weights_dict()
    assert len(pw) == 22, f"expected exact 22 Tree-of-Life paths, got {len(pw)}: {list(pw)}"
    # Verify exact softmax normalization on every TreePathRouter
    for r in (
        m.router_chesed_in,
        m.router_gevurah_in,
        m.router_tiferet,
        m.router_netzach,
        m.router_hod,
        m.router_yesod,
        m.router_malkuth,
    ):
        assert abs(sum(r.weights_dict().values()) - 1.0) < 1e-2

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    loss, info, h_fin, daat_lat = m.chunked_multipass_loss(x, y)
    assert torch.isfinite(loss)
    assert daat_lat.shape == (2, 16, cfg.daat_rank)
    assert "p1_ce" in info and "p2_ce" in info
    loss.backward()

    # Every major node must receive finite non-None gradients
    for mod_name in ("keter_ffn", "daat", "chokhmah", "binah", "chesed", "gevurah", "tiferet_bridge", "tiferet_ffn", "netzach", "hod", "yesod"):
        mod = getattr(m, mod_name)
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert grads, f"{mod_name} received zero gradients"
        assert all(torch.isfinite(g).all() for g in grads), f"{mod_name} has non-finite grad"


def test_echo2_prefill_cache_matches_serial_forward_step() -> None:
    torch.manual_seed(7)
    cases = [
        ("loop2_full", 2, False, False, False),
        ("loop1_full", 1, False, False, False),
        ("loop2_zero_stp", 2, True, False, False),
        ("loop2_zero_ca3", 2, False, True, False),
        ("loop2_zero_daat", 2, False, False, True),
    ]
    prompt = torch.randint(0, 256, (2, 11))
    cont = torch.randint(0, 256, (2, 4))
    full = torch.cat([prompt, cont], dim=1)

    for name, passes, z_stp, z_ca3, z_daat in cases:
        cfg = Echo2Config.from_preset("etz_tiny")
        cfg.loop_passes = passes
        m = Echo2ForCausalLM(cfg).eval()
        with torch.no_grad():
            c_ser = m.init_cache(2, max_cache_len=32)
            ser_logits = []
            for t in range(full.size(1)):
                l_t = m.forward_step(full[:, t : t + 1], c_ser, zero_stp=z_stp, zero_ca3=z_ca3, zero_daat=z_daat)
                if t >= prompt.size(1) - 1:
                    ser_logits.append(l_t)

            c_par = m.init_cache(2, max_cache_len=32)
            par_logits = [
                m.prefill_cache(prompt, c_par, zero_stp=z_stp, zero_ca3=z_ca3, zero_daat=z_daat)
            ]
            for t in range(cont.size(1)):
                par_logits.append(
                    m.forward_step(cont[:, t : t + 1], c_par, zero_stp=z_stp, zero_ca3=z_ca3, zero_daat=z_daat)
                )

            assert c_par.pos == c_ser.pos
            for i, (ls, lp) in enumerate(zip(ser_logits, par_logits)):
                torch.testing.assert_close(lp, ls, atol=1e-4, rtol=1e-4, msg=f"{name} step {i}")


def test_echo2_static_decoder_matches_generate() -> None:
    torch.manual_seed(13)
    cfg = Echo2Config.from_preset("etz_tiny")
    m = Echo2ForCausalLM(cfg).eval()
    prompt = torch.randint(0, 256, (1, 14))
    ref = m.generate(prompt, max_new_tokens=12, temperature=0.0, eos_token_id=None)[:, 14:]
    dec = Echo2StaticDecoder(m, batch_size=1, max_cache_len=32)
    # Explicit causal mask regression check: row `pos` attends strictly to [0..pos]
    for pos in (0, 1, 13, 31):
        assert dec.mask_table[pos, : pos + 1].all(), f"mask_table dropped past token at pos={pos}"
        if pos + 1 < dec.max_cache_len:
            assert (~dec.mask_table[pos, pos + 1 :]).all(), f"mask_table leaked future slot at pos={pos}"
    dec.prefill(prompt)
    got = dec.decode(12)
    assert torch.equal(got, ref), f"Static decoder mismatch: {got.tolist()} vs {ref.tolist()}"
