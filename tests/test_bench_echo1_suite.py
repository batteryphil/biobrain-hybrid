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
