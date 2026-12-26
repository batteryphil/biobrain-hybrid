"""CPU-only unit tests verifying Echo 1.0 SFT encoding, masking, padding invariance, and dataset audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _REPO_ROOT / "scripts"
for _p in (str(_REPO_ROOT), str(_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM
from biobrain_hybrid.primal_ops import primal_step_context
from biobrain_hybrid.primal_q8_ops import PrimalQ8LoopOptimizer, convert_to_primal_q8
from sft_echo1 import EOS_ID, collate_bucketed_batch, encode_conversation, masked_chunked_ce


def _tiny_cfg() -> BioHybridConfig:
    return BioHybridConfig(
        vocab_size=256,
        emb_dim=64,
        d_model=64,
        n_layers=4,
        ca3_layers=(3,),
        n_heads_ca3=4,
        kv_heads_ca3=2,
        stp_heads=2,
        stp_dk=32,
        ffn_bio=128,
        ffn_ca3=128,
        max_seq_len=256,
        tied_embeddings=True,
        ce_chunk_toks=64,
        loop_start=1,
        loop_end=3,
        loop_passes=2,
        use_kan_bridge=True,
        bridge_rank=32,
        bridge_grid=4,
        use_attn_res=True,
        attn_res_block_size=2,
        logit_softcap=30.0,
    )


def _get_tok():
    return AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True)


def test_encode_conversation_single_and_multiturn():
    tok = _get_tok()
    enc = encode_conversation(
        [("What is photosynthesis?", "Plants convert sunlight, water, and carbon dioxide into glucose and oxygen.")],
        tok,
        max_len=256,
    )
    assert enc is not None
    ids, labels = enc
    assert ids[-1] == EOS_ID and labels[-1] == EOS_ID
    assert labels[0] == -100
    first_sup = next(i for i, v in enumerate(labels) if v != -100)
    prompt_decoded = tok.decode(ids[:first_sup], skip_special_tokens=False)
    assert prompt_decoded == "User:\nWhat is photosynthesis?\n\nAssistant:\n"
    assert labels[first_sup:] == ids[first_sup:]

    # Multi-turn masks second prompt cleanly too
    enc2 = encode_conversation(
        [
            ("Hi there!", "Hello! How can I help you today?"),
            ("Give me a prime number.", "Seven is a prime number."),
        ],
        tok,
        max_len=256,
    )
    assert enc2 is not None
    ids2, lbl2 = enc2
    assert ids2[-1] == EOS_ID and lbl2[-1] == EOS_ID
    assert sum(1 for v in lbl2 if v == EOS_ID) == 2
    assert -100 in lbl2[lbl2.index(EOS_ID) + 1 :]

    # Never truncates > max_len
    too_long = encode_conversation([("Explain.", "word " * 200)], tok, max_len=64)
    assert too_long is None


def test_collate_bucketed_batch_shift_and_padding():
    s1 = ([10, 11, 12, 13, 0], [-100, -100, 12, 13, 0])
    s2 = ([20, 21, 22, 0], [-100, 21, 22, 0])
    x, y = collate_bucketed_batch([s1, s2], pad_id=0, pad_mult=64)
    assert x.shape == (2, 64) and y.shape == (2, 64)
    assert x[0, :4].tolist() == [10, 11, 12, 13]
    assert y[0, :4].tolist() == [-100, 12, 13, 0]
    assert (y[0, 4:] == -100).all()
    assert x[1, :3].tolist() == [20, 21, 22]
    assert y[1, :3].tolist() == [21, 22, 0]
    assert (y[1, 3:] == -100).all()


def test_masked_chunked_ce_exact_and_right_pad_invariant():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = BioHybridForCausalLM(cfg).float().eval()

    x_base = torch.randint(1, 200, (2, 20))
    y_base = torch.full((2, 20), -100, dtype=torch.long)
    y_base[:, 8:] = torch.randint(1, 200, (2, 12))

    # Compare masked_chunked_ce vs naive FP32 cross_entropy(..., ignore_index=-100)
    with torch.no_grad():
        h_base, _ = model.forward_hidden(x_base, return_pass_hiddens=True)
        loss_masked = masked_chunked_ce(model, h_base.reshape(-1, cfg.emb_dim), y_base.reshape(-1))
        logits = F.linear(h_base, model.emb.weight)
        logits = torch.tanh(logits * (1.0 / cfg.logit_softcap)) * cfg.logit_softcap
        loss_ref = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y_base.reshape(-1), ignore_index=-100)
        assert torch.allclose(loss_masked, loss_ref, atol=1e-5, rtol=1e-5), f"{loss_masked} vs {loss_ref}"

        # Right-padding invariance (+32 and +64 pad tokens with label -100)
        for extra in (32, 64):
            x_pad = F.pad(x_base, (0, extra), value=0)
            y_pad = F.pad(y_base, (0, extra), value=-100)
            h_pad, _ = model.forward_hidden(x_pad, return_pass_hiddens=True)
            loss_pad = masked_chunked_ce(model, h_pad.reshape(-1, cfg.emb_dim), y_pad.reshape(-1))
            diff = abs(float(loss_pad.item()) - float(loss_masked.item()))
            assert diff < 1e-4, f"Right-pad bleed detected for extra={extra}: diff={diff}"


def test_sft_2step_smoke_bf16_adamw_and_primal_q8():
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    x = torch.randint(1, 200, (2, 32))
    y = torch.full((2, 32), -100, dtype=torch.long)
    y[:, 12:] = x[:, 12:].roll(-1, dims=1)

    # bf16_adamw mode
    m1 = BioHybridForCausalLM(cfg).float()
    opt1 = torch.optim.AdamW(m1.parameters(), lr=5e-3)
    losses = []
    for _ in range(3):
        opt1.zero_grad()
        hf, ph = m1.forward_hidden(x, return_pass_hiddens=True)
        lp2 = masked_chunked_ce(m1, hf.reshape(-1, cfg.emb_dim), y.reshape(-1))
        lp1 = masked_chunked_ce(m1, m1.norm_f(ph[0].reshape(-1, cfg.d_model)), y.reshape(-1))
        loss = 0.9 * lp2 + 0.1 * lp1
        assert torch.isfinite(loss)
        loss.backward()
        opt1.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]

    # primal_q8 mode
    m2 = BioHybridForCausalLM(cfg).float()
    pl = convert_to_primal_q8(m2, headroom=1.05, cache_loop_dequant=True)
    opt2 = PrimalQ8LoopOptimizer(m2, pl, lr_max=1e-3, lr_min=1e-4, vote_gain_start=2.0, warmup_steps=1, total_steps=10)
    for _ in range(2):
        opt2.zero_grad()
        with primal_step_context(pl, cache_dequant=True):
            hf, _ = m2.forward_hidden(x, return_pass_hiddens=True)
            loss = masked_chunked_ce(m2, hf.reshape(-1, cfg.emb_dim), y.reshape(-1))
            assert torch.isfinite(loss)
            loss.backward()
        opt2.step()


def test_prepared_sft_dataset_audit_if_present():
    audit_path = Path("/data/biobrain_lm/sft_echo1/dataset_audit.json")
    if not audit_path.exists():
        pytest.skip("SFT dataset not yet built")
    audit = json.loads(audit_path.read_text())
    assert audit["eos_ok_pct"] == 100.0
    assert audit["oob_count"] == 0
    assert audit["zero_sup_count"] == 0
    assert audit["len_max"] <= 768
    assert audit["total_examples"] >= 25000
    assert audit["supervised_pct"] >= 35.0
