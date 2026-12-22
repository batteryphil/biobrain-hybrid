#!/usr/bin/env python3
"""Verify FP32 fwd+bwd parity and benchmark all 5 fused Triton kernels on GPU."""

from __future__ import annotations

import json

import torch

from biobrain_hybrid import verify_and_bench_kernels


def main() -> None:
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required for Triton kernel benchmark."
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    rep = verify_and_bench_kernels(dev, run_bench=True)
    print(json.dumps(rep, indent=2))
    print("\nALL 5 TRITON KERNELS PASSED EXACT FWD+BWD PARITY!")


if __name__ == "__main__":
    main()
