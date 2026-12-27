"""CPU unit tests for BioBrainLiveSession: 24-stage trace parity, undo/restore, patches,
breakpoints, directional edits, RogueLM 90-deg rotation, MEMIT teaching, and controls."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biobrain_hybrid.live_weights import BioBrainLiveSession, exact_mcnemar_p  # noqa: E402
from biobrain_hybrid.modeling import BioHybridConfig, BioHybridForCausalLM  # noqa: E402


class _TinyTokenizer:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False):
        return [1 + (b % 250) for b in text.encode("utf-8")]

    def decode(self, ids):
        return "".join(chr(32 + ((int(i) - 1) % 90)) for i in ids)


def _make_tiny_session() -> BioBrainLiveSession:
    torch.manual_seed(123)
    cfg = BioHybridConfig(
        vocab_size=256,
        emb_dim=48,
        d_model=48,
        n_layers=8,
        ca3_layers=(3, 7),
        n_heads_ca3=4,
        kv_heads_ca3=2,
        stp_heads=4,
        stp_dk=12,
        ffn_bio=96,
        ffn_ca3=96,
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
    )
    model = BioHybridForCausalLM(cfg).eval()
    # Make kan_bridge non-zero so Pass 1 -> Pass 2 bridge is active in unit tests
    with torch.no_grad():
        model.kan_bridge.up_proj.weight.normal_(0.0, 0.05)
    return BioBrainLiveSession(model=model, tokenizer=_TinyTokenizer(), device=torch.device("cpu"), label="tiny_loop")


def test_trace_forward_matches_model_forward_and_breakpoints_work() -> None:
    sess = _make_tiny_session()
    prompt = "The capital of France is"
    tr = sess.trace_forward(prompt, top_k=3)
    ids = sess.encode(prompt)
    with torch.no_grad():
        ref_logits = sess.model(ids)[0, -1, :].float()
    max_err = float((tr["final_logits"] - ref_logits).abs().max().item())
    assert max_err < 1e-4, f"Trace forward diverged from model.forward by {max_err}"

    stage_names = [s["stage"] for s in tr["stages"]]
    assert "kan_bridge_p1" in stage_names
    assert any(s.startswith("p1.") for s in stage_names)
    assert any(s.startswith("p2.") for s in stage_names)

    # Breakpoint intervention on kan_bridge_p1 must deterministically shift logits
    tr_iv = sess.trace_forward(prompt, top_k=3, interventions={"kan_bridge_p1": {"op": "scale_delta", "factor": 3.0}})
    diff_iv = float((tr_iv["final_logits"] - ref_logits).abs().max().item())
    assert diff_iv > 1e-3, "Expected kan_bridge_p1 intervention to change final logits"


def test_edit_undo_restore_and_sparse_patch_roundtrip(tmp_path: Path) -> None:
    sess = _make_tiny_session()
    name = "blocks.4.mlp.w_down.weight"
    orig_w = sess._params[name].detach().clone()

    sess.edit_tensor(name, op="scale", value=1.25, row=0)
    assert len(sess.diff_summary()) == 1
    assert not torch.allclose(sess._params[name], orig_w)

    patch_path = tmp_path / "test_patch.pt"
    info = sess.save_patch(patch_path, note="unit test")
    assert info["n_tensors"] == 1 and patch_path.exists()

    sess.undo()
    assert torch.allclose(sess._params[name], orig_w, atol=1e-6)

    sess.load_patch(patch_path, scale=1.0)
    assert len(sess.diff_summary()) == 1
    assert torch.allclose(sess._params[name][0], orig_w[0] * 1.25, atol=1e-5)

    sess.restore_all()
    assert len(sess.diff_summary()) == 0
    assert torch.allclose(sess._params[name], orig_w, atol=1e-6)


def test_directional_edit_and_roguelm_rotation_preserve_norms() -> None:
    sess = _make_tiny_session()
    res_dir = sess.apply_directional_edit(
        contrast_pairs=[("good science answer", "bad wrong refusal"), ("clear math proof", "evasive dodge")],
        layers=[4, 5],
        strength=1.0,
        mode="ablate",
    )
    assert len(res_dir["tensors"]) == 2
    sess.restore_all()

    w_before = sess._params["blocks.5.mlp.w_down.weight"].detach().float().clone()
    res_rot = sess.apply_neuron_rotation(
        target_prompts=["science target prompt", "another target"],
        ref_prompts=["ordinary english text", "plain reference sentence"],
        layers=[5],
        top_k=4,
        angle_deg=90.0,
    )
    assert res_rot["pairs_rotated"] == 4
    w_after = sess._params["blocks.5.mlp.w_down.weight"].detach().float().clone()
    # Pure orthogonal 90-degree column rotation must preserve total Frobenius norm
    assert abs(float(w_after.norm().item()) - float(w_before.norm().item())) < 1e-4
    sess.restore_all()


def test_memit_fact_injection_and_norm_matched_controls() -> None:
    sess = _make_tiny_session()
    refs = ["hello world general text", "numbers and letters in order", "planets orbit the sun"]
    facts = [{"prompt": "Question: Capital of Alpha? Answer:", "target": " Beta", "wrong": " Gamma"}]
    res = sess.teach_facts_memit(
        facts=facts,
        layers=[5, 6],
        reg_lambda=50.0,
        v_steps=18,
        v_lr=0.3,
        max_v_norm=4.0,
        ref_texts=refs,
    )
    assert res["mean_push"] > 0.2, f"Expected MEMIT to push target margin upward, got {res}"
    assert res["ref_kl"]["mean_kl"] >= 0.0

    # Verify controls run cleanly and restore active edited weights
    heldout = [
        {"prompt": "Question: Capital of Alpha? Answer:", "choices": [" Beta", " Gamma"], "label": 0},
        {"prompt": "Test item two:", "choices": [" A", " B"], "label": 1},
    ]
    w_edited = sess._params["blocks.6.mlp.w_down.weight"].detach().clone()
    ctrl = sess.verify_current_edit_with_controls(heldout, n_random=2, ref_texts=refs)
    assert len(ctrl["random_controls"]) == 2
    assert 0.0 <= ctrl["paired_delta"]["mcnemar_p"] <= 1.0
    assert torch.allclose(sess._params["blocks.6.mlp.w_down.weight"], w_edited, atol=1e-6)
    assert exact_mcnemar_p(0, 10) < 0.01
