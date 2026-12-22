# Compute Grant Applications & Launch Kit

Ready-to-submit templates grounded in verified numbers from [`results/`](../results/).
Replace bracketed placeholders (like `[YOUR EMAIL]`) before sending.

---

## 1. AMD Developer Cloud / ROCm Research Credits *(Best Natural Fit!)*

**Subject / Project Title:** `BioBrain-Hybrid: Open-Source ROCm Triton 3:1 O(1) STP + CA3 Hybrid LMs`

**Summary (paste into application):**
> I am an independent ML researcher building open-weight, memory-efficient hybrid language models (**Apache-2.0**) directly on **AMD ROCm**. On a single consumer **16 GB Radeon RX 9060 XT (`gfx1200`)**, I wrote 5 custom fused forward+backward Triton kernels (`dual_exp_scan`: **248× speedup**, `stp_memory`: **103× speedup**, `gamma_6tick`: **42×**, `point_lif_2tick`: **16.5×**; all passing exact FP32 fwd+bwd parity ≤ `2.3e-5`).
>
> In a strictly controlled 3-arm `50.38M`-parameter experiment (same seed, exact same `104.86M` tokens, ±`0.023%` params), our 3:1 `O(1)` STP + Dual-Timescale Scan + CA3 Attention hybrid **beat a matched 12-layer Llama-style Transformer on unseen 8-domain multi-step math (`76.67%` vs `70.00%`)** with a **`4×` smaller KV cache** (`6.75` vs `27.0 KB/tok`).
>
> Scaled to `3.00B` real tokens (`FineWeb-Edu + FineMath-4plus + Cosmopedia-v2`, `28.95 hrs` total) on one RX 9060 XT, the flagship `50.37M` model scores (100%-full-split, zero subsampling) **`45.92%` ARC-Easy**, **`68.20%` SciQ**, **`59.79%` PIQA**, **`21.73%` LAMBADA**, and **`27.35%` HellaSwag** (ALL `10,042` rows) — beating `Pythia-70M` (`300B` tokens) and `Cerebras-GPT-111M` across all five benchmarks, with a **`17.5×–19.3×` PPL collapse when STP is lesioned** (dependence nearly doubled from `1B → 3B`), plus **`547 tok/s` lossless `Q8_G32` pure-CPU `O(1)` streaming decode**.
>
> **Requested Compute:** `1×–8× MI300X` credits (`~200–500 GPU-hours`) to:
> 1. Port and benchmark our fused Triton Delta-STP kernels on CDNA3 (`gfx942`), publishing all benchmarks openly.
> 2. Train a controlled `150M @ 10B` token BioBrain-Hybrid vs Transformer pair with `4K–16K` long-context evaluation.
> 3. Run an Apache-2.0 `1.5B` Attention → STP transplant demonstrating `128K`-context serving with `4×` smaller KV cache on consumer AMD GPUs.
>
> **Links:** GitHub: `https://github.com/batteryphil/biobrain-hybrid` | Weights: `https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-3B` | Contact: `[YOUR EMAIL]`

---

## 2. Google TPU Research Cloud (TRC)

**Project Summary:**
> Open-science evaluation of `3:1 O(1)` Short-Term Plasticity (fast-weight associative memory) + Dual-Timescale Exponential Scan + sparse Attention hybrids. We have already demonstrated controlled parameter-matched gains over a Llama-style Transformer at `50.38M` parameters (`76.67%` vs `70.00%` unseen 8-domain math, `4×` smaller KV cache) and released full code, 100%-full-split benchmarks, and Apache-2.0 weights trained to `3.00B` real tokens (`45.92%` ARC-E, `68.20%` SciQ, `59.79%` PIQA, `21.73%` LAMBADA, `17.5×–19.3×` causal STP lesion).
>
> **Goal on TRC:** Validate scaling laws from `150M → 1.5B` (chunkwise matmul Delta-STP implemented in JAX/Pallas or PyTorch/XLA) against compute-matched Transformers on `10B–50B` FineWeb-Edu + FineMath tokens, publishing all checkpoints, logs, and code under Apache-2.0.
>
> **Links:** `https://github.com/batteryphil/biobrain-hybrid` | `https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-3B`

---

## 3. Indie Compute Grants (Modal / Lambda / Hugging Face / Prime Intellect)

**Short Pitch:**
> Built a custom 3:1 `O(1)` STP + CA3 Attention hybrid LM with custom fused Triton kernels on a single 16 GB AMD GPU:
> - **248× / 103×** faster custom Triton fwd+bwd kernels (ROCm & CUDA compatible).
> - **Beat a matched 50M Transformer** on unseen 8-domain math (`76.7%` vs `70.0%`) with **4× smaller KV cache**.
> - **Full `50M @ 3.0B` open release** (100%-full-split, zero subsampling) hits `45.92%` ARC-E, `68.20%` SciQ, `59.79%` PIQA, `21.73%` LAMBADA, `27.35%` HellaSwag (ALL `10,042`) — beating `Pythia-70M` and `Cerebras-111M` with **`17.5×–19.3×` causal STP lesion proof** and **`547 tok/s` lossless pure-CPU `O(1)` decode**.
>
> Looking for `$40–$1,500` in GPU credits to run **Gate 1 (`150M @ 10B` w/ chunkwise Delta-STP)** and **Gate 2 (`1.5B` Attention→STP transplant)** and release everything openly under Apache-2.0.
> GitHub: `https://github.com/batteryphil/biobrain-hybrid` | HF: `https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-3B`

---

## 4. Community Launch Post (`r/LocalLLaMA` / X / HF Blog)

**Title:** *I trained a 50M 3:1 hybrid LM (O(1) Short-Term Plasticity + CA3 Attention, 4× smaller KV cache) to 3B tokens solo on a single 16 GB AMD RX 9060 XT — custom ROCm Triton kernels + 547 tok/s lossless CPU decode [Apache-2.0]*

**Body:**
> Solo hobbyist here — wanted to test whether a bio-inspired 3:1 hybrid (`9` layers of `O(1)` vesicle-gated Short-Term Plasticity + dual-timescale exponential scan, `3` layers of RoPE attention) could hold its own against a standard Llama-style Transformer under strict parameter and token control.
>
> Everything was trained solo on a single **16 GB AMD RX 9060 XT (ROCm)** with custom fused Triton fwd+bwd kernels (CUDA-compatible too):
> - `dual_exp_scan`: `207.55 ms → 0.84 ms` (**248× faster**)
> - `stp_memory`: `171.60 ms → 1.66 ms` (**103× faster**)
> - `gamma_6tick` (spiking ablation): `48.66 ms → 1.16 ms` (**42× faster**)
> - Plus a pure-C++ AVX-512 `O(1)` CPU streaming runtime (**`547 tok/s` lossless `Q8_G32`**, **`628 tok/s` `P4_G32`**, `125–153 tok/s` on 1 core).
>
> **Controlled 3-arm 50.38M test (±0.023% params, exact same 104.9M tokens, zero code):**
> - BioBrain v4 (6-tick discrete spiking): `46/120` (**38.3%**) unseen 8-domain math, `63.7%` silent neurons
> - Standard 12L Transformer (`27 KB/tok` KV): `84/120` (**70.0%**), Eng PPL `67.7`
> - **BioBrain-Hybrid 9:3 + SwiGLU (`6.75 KB/tok` KV, 4× smaller)**: **`92/120` (76.7%)**, tied Math PPL `1.249`!
>
> **Scaled to `3.00B` real tokens (`FineWeb-Edu + FineMath-4plus + Cosmopedia-v2`, 28.95h total on 1 GPU, 100%-full-split evals with zero subsampling):**
> - `ARC-Easy`: **`45.92%`** | `SciQ (w/ sup)`: **`68.20%`** | `PIQA`: **`59.79%`** | `LAMBADA`: **`21.73%`** (`+5.39%` over 1B!) | `HellaSwag (ALL 10,042)`: **`27.35%`** *(caught an unshuffled 2K-row slice earlier that inflated 2K to 31.15% — only full splits reported!)*
> - Near-chance @ 50M (honest): `ARC-C 23.55%`, `OpenBookQA 24.80%`, `BoolQ 49.11%`, `WinoGrande 50.83%`.
> - Causal lesion (turning off STP with all 3 attention layers intact): PPL blows up **`17.5×–19.3×`** (nearly doubled from `9.4×–11.4×` at 1.0B!).
>
> Code, exact JSON logs, and Apache-2.0 weights:
> - GitHub: https://github.com/batteryphil/biobrain-hybrid
> - HuggingFace (3.0B): https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-3B
> - HuggingFace (1.0B): https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-1B
>
> Looking for small milestone grants (`~$40` for `150M @ 10B` Delta-STP vs Transformer, or `~$300–$500` for a `1.5B` Attention→STP transplant) to test scaling next — happy to answer questions or take feedback!
