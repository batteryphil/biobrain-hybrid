"""CPU unit tests for MMLU formatting and scripts/bench_echo1_suite.py helpers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bench_echo1_suite as suite
import eval_benchmarks as eb


def test_mmlu_item_format() -> None:
    row = {
        "subject": "high_school_physics",
        "question": "What is the SI unit of force?",
        "choices": ["Joule", "Newton", "Watt", "Pascal"],
        "answer": 1,
    }
    prompt, choices, gold = eb.mmlu_item(row)
    assert "high school physics" in prompt
    assert "B. Newton" in prompt
    assert choices == [" A", " B", " C", " D"]
    assert gold == 1
    assert "mmlu" in eb.VALID_TASKS
    assert "mmlu" not in eb.ALL_TASKS  # backward compatibility


def test_extract_gsm8k_answer() -> None:
    assert suite.extract_gsm8k_answer("Step 1: 3+4=7.\n#### 7") == "7"
    assert suite.extract_gsm8k_answer("Total cost is #### $1,234.00") == "1234"
    assert suite.extract_gsm8k_answer("So the answer is 42.5 meters.") == "42.5"
    assert suite.extract_gsm8k_answer("no numbers here") is None


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split()


def test_build_passkey_prompt_depth_placement() -> None:
    tok = _FakeTokenizer()
    p_early = suite.build_passkey_prompt(tok, "48291", target_tokens=300, depth=0.1)
    p_late = suite.build_passkey_prompt(tok, "48291", target_tokens=300, depth=0.9)
    assert "48291" in p_early and "48291" in p_late
    assert p_early.index("48291") < p_late.index("48291")
    assert p_early.endswith("The secret passkey is")


def test_bench_suite_quick_smoke_cpu(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "bench_echo1_suite.py"),
        "--quick-smoke",
        "--device",
        "cpu",
        "--out-dir",
        str(out_dir),
    ]
    subprocess.check_call(cmd)
    report = json.loads((out_dir / "suite_report.json").read_text())
    assert report["label"] == "quick_smoke"
    assert len(report["speed"]["prefill"]) == 2
    assert len(report["speed"]["decode_context_scaling"]) == 4
    assert len(report["speed"]["decode_batch_scaling"]) == 2
    assert (out_dir / "SUMMARY.md").exists()


def test_prefill_cache_matches_serial_forward_step() -> None:
    import torch
    from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM

    torch.manual_seed(0)
    configs = [
        (
            "looped",
            BioHybridConfig(
                vocab_size=128,
                emb_dim=32,
                d_model=32,
                n_layers=6,
                ca3_layers=(2, 5),
                n_heads_ca3=4,
                kv_heads_ca3=2,
                stp_heads=4,
                stp_dk=8,
                ffn_bio=64,
                ffn_ca3=64,
                max_seq_len=64,
                loop_start=1,
                loop_end=4,
                loop_passes=2,
                use_kan_bridge=True,
                bridge_rank=16,
                bridge_grid=4,
                use_attn_res=True,
                attn_res_block_size=2,
            ),
            False,
        ),
        (
            "looped_zero_stp",
            BioHybridConfig(
                vocab_size=128,
                emb_dim=32,
                d_model=32,
                n_layers=6,
                ca3_layers=(2, 5),
                n_heads_ca3=4,
                kv_heads_ca3=2,
                stp_heads=4,
                stp_dk=8,
                ffn_bio=64,
                ffn_ca3=64,
                max_seq_len=64,
                loop_start=1,
                loop_end=4,
                loop_passes=2,
                use_kan_bridge=True,
                bridge_rank=16,
                bridge_grid=4,
                use_attn_res=True,
                attn_res_block_size=2,
            ),
            True,
        ),
        (
            "non_looped",
            BioHybridConfig(
                vocab_size=128,
                emb_dim=32,
                d_model=32,
                n_layers=4,
                ca3_layers=(1, 3),
                n_heads_ca3=4,
                kv_heads_ca3=2,
                stp_heads=4,
                stp_dk=8,
                ffn_bio=64,
                ffn_ca3=64,
                max_seq_len=64,
                loop_passes=1,
                use_kan_bridge=False,
                use_attn_res=False,
            ),
            False,
        ),
    ]

    prompt = torch.randint(0, 128, (2, 13))
    cont = torch.randint(0, 128, (2, 4))
    full = torch.cat([prompt, cont], dim=1)

    for name, cfg, zero_stp in configs:
        m = BioHybridForCausalLM(cfg).eval()
        with torch.no_grad():
            # Serial baseline
            c_ser = m.init_cache(2)
            ser_logits = []
            for t in range(full.size(1)):
                l_t = m.forward_step(full[:, t : t + 1], c_ser, zero_stp=zero_stp)
                if t >= prompt.size(1) - 1:
                    ser_logits.append(l_t)

            # Parallel prefill + 4 incremental steps
            c_par = m.init_cache(2)
            par_logits = [m.prefill_cache(prompt, c_par, zero_stp=zero_stp)]
            for t in range(cont.size(1)):
                par_logits.append(m.forward_step(cont[:, t : t + 1], c_par, zero_stp=zero_stp))

            assert c_par.pos == c_ser.pos, f"{name}: pos mismatch"
            for i, (ls, lp) in enumerate(zip(ser_logits, par_logits)):
                torch.testing.assert_close(lp, ls, atol=1e-4, rtol=1e-4, msg=f"{name} step {i}")
