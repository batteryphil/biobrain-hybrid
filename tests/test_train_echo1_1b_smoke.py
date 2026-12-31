"""End-to-end CPU smoke tests for scripts/train_echo1_1b_adamw.py (train -> checkpoint -> resume -> milestone)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import pytest
import torch

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM
from biobrain_hybrid.infinite_stream import HFStreamSpec
from scripts.train_echo1_1b_adamw import build_arg_parser, compute_lr, run_training


def _char_encode(text: str) -> List[int]:
    return [min(127, ord(c)) for c in text]


def _make_mock_factory():
    corpus = {
        f"mock_{d}": [{"text": f"domain {d} doc {i} " + ("echo1 hybrid learning " * 5)} for i in range(25)]
        for d in ("fineweb", "cosmopedia", "finemath", "code", "reasoning")
    }
    corpus["HuggingFaceFW/fineweb-edu"] = corpus["mock_fineweb"]
    corpus["HuggingFaceTB/finemath"] = corpus["mock_finemath"]

    def _factory(spec: HFStreamSpec, seed: int, shuffle_buffer: int) -> Iterable[Dict[str, str]]:
        docs = list(corpus[spec.repo_id])
        off = seed % len(docs)
        return docs[off:] + docs[:off]

    return _factory


def test_wsd_and_cosine_lr_schedules():
    # WSD stays flat after warmup until cooldown starts
    assert compute_lr(0, 1000, warmup=10, lr_max=3e-4, lr_min=1.5e-5, schedule="wsd") == pytest.approx(3e-5)
    assert compute_lr(9, 1000, warmup=10, lr_max=3e-4, lr_min=1.5e-5, schedule="wsd") == pytest.approx(3e-4)
    assert compute_lr(500, 1000, warmup=10, lr_max=3e-4, lr_min=1.5e-5, schedule="wsd") == pytest.approx(3e-4)
    # Cooldown smoothly decays to lr_min
    mid = compute_lr(600, 1000, warmup=10, lr_max=3e-4, lr_min=1.5e-5, schedule="wsd", cooldown_start=500, cooldown_steps=200)
    end = compute_lr(700, 1000, warmup=10, lr_max=3e-4, lr_min=1.5e-5, schedule="wsd", cooldown_start=500, cooldown_steps=200)
    assert mid == pytest.approx(0.5 * (3e-4 + 1.5e-5))
    assert end == pytest.approx(1.5e-5)


def test_train_echo1_1b_adamw_train_resume_and_milestone_export(tmp_path: Path):
    cfg = BioHybridConfig(
        vocab_size=128,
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
        tied_embeddings=True,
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
    pools = {d: [HFStreamSpec(f"mock_{d}")] for d in ("fineweb", "cosmopedia", "finemath", "code", "reasoning")}
    factory = _make_mock_factory()
    out_dir = tmp_path / "run_echo1"

    # Phase 1: Train 3 steps (with JEPA active from step 1, checkpoint_mode="pass0")
    args1 = build_arg_parser().parse_args([
        "--out-dir", str(out_dir),
        "--steps", "3",
        "--batch-size", "2",
        "--seq-len", "16",
        "--grad-accum", "2",
        "--warmup", "2",
        "--lr-max", "1e-3",
        "--jepa-lambda", "0.025",
        "--jepa-start-step", "0",
        "--jepa-warmup", "1",
        "--val-seqs", "4",
        "--shuffle-buffer", "0",
        "--prefetch-batches", "2",
        "--log-every", "1",
        "--eval-every", "3",
        "--save-every", "3",
        "--milestone-toks", "256",
    ])
    res1 = run_training(
        args1,
        cfg_override=cfg,
        encode_fn_override=_char_encode,
        eos_token_id_override=0,
        pools_override=pools,
        stream_factory_override=factory,
        device_override=torch.device("cpu"),
    )
    assert res1["final_step"] == 3
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "best_bf16.pt").exists()
    assert (out_dir / "val_buffers.pt").exists()
    assert (out_dir / "config.json").exists()

    # Phase 2: Resume for 3 more steps -> must cross 256-token milestone (6 * 64 = 384 tok) and export BF16!
    args2 = build_arg_parser().parse_args([
        "--out-dir", str(out_dir),
        "--steps", "6",
        "--batch-size", "2",
        "--seq-len", "16",
        "--grad-accum", "2",
        "--warmup", "2",
        "--lr-max", "1e-3",
        "--jepa-lambda", "0.025",
        "--jepa-start-step", "0",
        "--jepa-warmup", "1",
        "--val-seqs", "4",
        "--shuffle-buffer", "0",
        "--prefetch-batches", "2",
        "--log-every", "1",
        "--eval-every", "3",
        "--save-every", "3",
        "--milestone-toks", "256",
        "--resume",
    ])
    res2 = run_training(
        args2,
        cfg_override=cfg,
        encode_fn_override=_char_encode,
        eos_token_id_override=0,
        pools_override=pools,
        stream_factory_override=factory,
        device_override=torch.device("cpu"),
    )
    assert res2["final_step"] == 6
    m_ckpt = out_dir / "milestone_256tok_bf16.pt"
    assert m_ckpt.exists()
    # Verify strict reload of exported BF16 milestone weights
    sd = torch.load(m_ckpt, map_location="cpu", weights_only=True)
    m_reload = BioHybridForCausalLM(BioHybridConfig.from_json(out_dir / "config.json"))
    m_reload.load_state_dict(sd, strict=True)
    with torch.no_grad():
        assert torch.isfinite(m_reload(torch.randint(0, 128, (1, 8)))).all()
