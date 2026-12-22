# BioBrain-Hybrid Scaling Roadmap (`50M → 150M → 1.5B → 7B`)

This roadmap defines a disciplined **4-gate scaling ladder** so compute is only committed after each architectural upgrade clears an objective benchmark gate.

## Current Baseline (Gate 0 — Verified & Released)
- **`BioBrain-Hybrid-50M-3B`**: `50,369,304` params, `6.75 KB/tok` BF16 KV cache (`4×` smaller than Transformer), `28.8K tok/s` on 1× AMD RX 9060 XT (`8.22 GB` peak VRAM, `28.95 hrs` total across `3.00B` tokens: `FineWeb-Edu + FineMath-4plus + Cosmopedia-v2`).
- Beat matched `50.38M` Llama-style Transformer on unseen 8-domain math (`76.67%` vs `70.00%`, `104.9M` tokens).
- **100%-Full-Split Benchmarks (`3.00B`, zero subsampling):** `ARC-Easy` **`45.92%`**, `SciQ w/ support` **`68.20%` (`67.7%` norm)**, `PIQA` **`59.79%`**, `LAMBADA` **`21.73%`** (`1,120/5,153`), `HellaSwag` **`27.35%`** (ALL `10,042`), `FineWeb-Edu PPL` **`31.96`**, `FineMath PPL` **`11.58`**, `WikiText-2 PPL` **`56.04`**.
- **Causal STP Lesion (`3.00B`):** **`17.5×–19.3×`** PPL collapse (`9.4×–11.4×` at `1.0B` → `17.5×–19.3×` at `3.0B`) with all 3 CA3 attention layers left intact.
- **Pure-CPU `O(1)` Streaming Decode (`50M`):** `547.0 tok/s` lossless `Q8_G32` (`54.5 MiB`, `+0.16` PPL) / `628.2 tok/s` `P4_G32` (`125–153 tok/s` single-core).

---

## Gate 1 — `150M @ 10B` + Chunkwise Tensor-Core Delta-STP (`~$35–$45` cloud)
- **Kernel upgrade:** Replace token-by-token EMA STP with **chunkwise (`C=64`) WY / Tensor-Core Delta-STP** (`S_t = a·S_{t-1} + β·k_t(v_t − S_{t-1}^T k_t)^T`), enabling high Tensor Core utilization (`>50%` MFU) and stronger long-context associative recall without overwriting.
- **Controlled test:** `150M` BioBrain-Hybrid vs `150M` RoPE SwiGLU Transformer on the exact same `10B` tokens + `4K–16K` needle-in-a-haystack.
- **Compute:** `1× H100` (`~16–20 hrs`) or `1× MI300X` (`~14–18 hrs`).

## Gate 2 — `1.5B` Attention → STP "Transplant" (`~$100–$300` cloud)
Instead of paying `100×` more to retrain world knowledge from scratch:
- Start from a strong open Apache-2.0 `1.5B` Transformer.
- Keep embeddings, all MLPs, and every 4th attention layer (`25%` CA3).
- Replace the other `75%` of attention layers with `O(1)` Delta-STP + DualExpScan layers.
- Align/distill on `5B–15B` tokens (MOHAWK/RADLADS-style).
- **Success bar:** ≥97% of teacher benchmark average with **`4×` smaller KV cache** and faster `16K–64K` long-context decode.

## Gate 3 — `7B` Transplant (`~$500–$2,000` cloud)
- Apply the verified Gate 2 transplant directly to an open Apache-2.0 `7B` base (`4.0 GB` Q4 weights + `~4.5 GB` KV/STP state at **`128K` context** — fits easily on a single consumer `12–16 GB` GPU!).

## Gate 4 — From-Scratch `BioHybrid-7B @ 700B` (`~$31K–$44K` cluster)
- **Total FLOPs (`6 · N · D`):** `2.94 × 10²² FLOPs` (`29.4 ZettaFLOPs`).
- **Config:** `d=4096, 32 layers (24 Delta-STP : 8 CA3 4:1 GQA), vocab=65536 untied` (`32.8 KB/tok` KV cache vs `131 KB/tok` for Llama-3-8B).
- **Compute:** `64× H100 SXM5` for `~9.1 days` (FP8) or `12.8 days` (BF16) — `~14,000–19,700 H100-hours`.
- **Stack:** FSDP2 + FP8 + Context Parallelism (`4K → 32K → 128K` curriculum) + SFT + verifiable Math GRPO.
