"""Unit tests for biobrain_hybrid.infinite_stream (packing, infinite wrap, exact resume, curriculum switch)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import torch

from biobrain_hybrid.infinite_stream import (
    HFStreamSpec,
    InfiniteEchoDataLoader,
    ResumableDomainPacker,
    build_or_load_val_buffers,
    format_example,
)


def _char_encode(text: str) -> List[int]:
    return [min(255, ord(c)) for c in text]


def _make_mock_factory(corpus: Dict[str, List[Dict[str, str]]]):
    def _factory(spec: HFStreamSpec, seed: int, shuffle_buffer: int) -> Iterable[Dict[str, str]]:
        docs = list(corpus[spec.repo_id])
        # Deterministic permutation by seed so epoch increments visibly re-order
        step = (seed % max(1, len(docs)))
        return docs[step:] + docs[:step]

    return _factory


def test_format_example_all_modes():
    assert format_example({"text": "hello"}, "text") == "hello"
    assert "User:\nx\n\nAssistant:\ny" == format_example({"input": "x", "output": "y"}, "code_io")
    assert "User:\nq\n\nAssistant:\na" == format_example({"query": "q", "answer": "a"}, "qa_code")
    assert "User:\ni\n\nAssistant:\nr" == format_example({"instruction": "i", "response": "r"}, "inst_resp")
    assert "Problem:\np\n\nSolution:\ns" == format_example({"problem": "p", "solution": "s"}, "prob_sol")
    assert "User:\nhi\n\nAssistant:\nhey" == format_example(
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey"}]},
        "messages",
    )
    assert "User:\nhi\n\nAssistant:\nhey" == format_example(
        {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hey"}]},
        "conversations",
    )


def test_infinite_auto_wrap_across_multiple_epochs():
    corpus = {
        "ds_a": [{"text": f"alpha document number {i} with enough characters to pack cleanly!"} for i in range(4)],
        "ds_b": [{"text": f"beta document number {i} with enough characters to pack cleanly!"} for i in range(3)],
    }
    packer = ResumableDomainPacker(
        name="tiny",
        specs=[HFStreamSpec("ds_a"), HFStreamSpec("ds_b")],
        encode_fn=_char_encode,
        eos_token_id=0,
        seq_len=32,
        seed=7,
        shuffle_buffer=0,
        stream_factory=_make_mock_factory(corpus),
    )
    seqs = [packer.next_sequence() for _ in range(40)]
    assert len(seqs) == 40
    assert all(s.shape == (33,) for s in seqs)
    assert packer.epoch >= 2, f"expected infinite auto-wrap across epochs, got epoch={packer.epoch}"


def test_dataloader_exact_resume_and_prefetch_parity():
    corpus = {
        f"dom_{d}": [
            {"text": f"domain {d} sample {i} " + ("abcdefg " * 8)}
            for i in range(30)
        ]
        for d in ("fineweb", "cosmopedia", "finemath", "code", "reasoning")
    }
    pools = {d: [HFStreamSpec(f"dom_{d}")] for d in ("fineweb", "cosmopedia", "finemath", "code", "reasoning")}
    factory = _make_mock_factory(corpus)
    weights = {"fineweb": 0.5, "cosmopedia": 0.2, "finemath": 0.15, "code": 0.1, "reasoning": 0.05}

    # Reference uninterrupted loader (async prefetch enabled!)
    ref = InfiniteEchoDataLoader(
        encode_fn=_char_encode,
        eos_token_id=0,
        seq_len=32,
        batch_size=4,
        seed=123,
        pools=pools,
        initial_weights=weights,
        shuffle_buffer=0,
        skip_val_docs={"fineweb": 2, "finemath": 2},
        prefetch_batches=4,
        stream_factory=factory,
    )
    try:
        for _ in range(5):
            x, y = ref.next_batch()
            assert x.shape == (4, 32) and y.shape == (4, 32)
            assert torch.equal(x[:, 1:], y[:, :-1])

        snap = ref.state_dict()
        expected = [ref.next_batch() for _ in range(6)]
    finally:
        ref.close()

    # Restored loader must reproduce exact same 6 next batches even with async prefetch!
    resumed = InfiniteEchoDataLoader(
        encode_fn=_char_encode,
        eos_token_id=0,
        seq_len=32,
        batch_size=4,
        seed=999,  # intentionally different seed — state_dict must override!
        pools=pools,
        initial_weights=weights,
        shuffle_buffer=0,
        skip_val_docs={"fineweb": 2, "finemath": 2},
        prefetch_batches=4,
        stream_factory=factory,
    )
    try:
        resumed.load_state_dict(snap)
        got = [resumed.next_batch() for _ in range(6)]
    finally:
        resumed.close()

    for idx, ((ex_x, ex_y), (gx, gy)) in enumerate(zip(expected, got)):
        assert torch.equal(ex_x, gx), f"x mismatch after resume at batch {idx}"
        assert torch.equal(ex_y, gy), f"y mismatch after resume at batch {idx}"


def test_build_or_load_val_buffers_caching(tmp_path: Path):
    corpus = {
        "HuggingFaceFW/fineweb-edu": [{"text": f"edu val doc {i} " + ("science " * 12)} for i in range(20)],
        "HuggingFaceTB/finemath": [{"text": f"math val doc {i} " + ("theorem " * 12)} for i in range(20)],
    }
    cache_p = tmp_path / "val_buffers.pt"
    buf1 = build_or_load_val_buffers(
        cache_p, _char_encode, eos_token_id=0, val_seqs=8, seq_len=32, stream_factory=_make_mock_factory(corpus)
    )
    assert cache_p.exists()
    assert buf1["fineweb"].shape == (8, 33)
    assert buf1["finemath"].shape == (8, 33)
    # Second call loads from cache without calling factory
    buf2 = build_or_load_val_buffers(
        cache_p, _char_encode, eos_token_id=0, val_seqs=8, seq_len=32, stream_factory=None
    )
    assert torch.equal(buf1["fineweb"], buf2["fineweb"])
    assert torch.equal(buf1["finemath"], buf2["finemath"])
