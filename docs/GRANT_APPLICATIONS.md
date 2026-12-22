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
> Scaled to `1.00B` real tokens (`84.4%` FineWeb-Edu + `15.6%` FineMath-4plus) on one RX 9060 XT, the released `50.37M` model scores **`44.57%` ARC-Easy**, **`66.00%` (`67.1%` norm) SciQ**, **`58.49%` PIQA**, and **`31.15%` HellaSwag** (`9.4×–11.4×` PPL collapse when STP is lesioned).
>
> **Requested Compute:** `1×–8× MI300X` credits (`~200–500 GPU-hours`) to:
> 1. Port and benchmark our fused Triton Delta-STP kernels on CDNA3 (`gfx942`), publishing all benchmarks openly.
> 2. Train a controlled `150M @ 10B` token BioBrain-Hybrid vs Transformer pair with `4K–16K` long-context evaluation.
> 3. Run an Apache-2.0 `1.5B` Attention → STP transplant demonstrating `128K`-context serving with `4×` smaller KV cache on consumer AMD GPUs.
>
> **Links:** GitHub: `https://github.com/batteryphil/biobrain-hybrid` | Weights: `https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-1B` | Contact: `[YOUR EMAIL]`

---

## 2. Google TPU Research Cloud (TRC)

**Project Summary:**
> Open-science evaluation of `3:1 O(1)` Short-Term Plasticity (fast-weight associative memory) + Dual-Timescale Exponential Scan + sparse Attention hybrids. We have already demonstrated controlled parameter-matched gains over a Llama-style Transformer at `50.38M` parameters (`76.67%` vs `70.00%` unseen 8-domain math, `4×` smaller KV cache) and released full code, benchmarks, and Apache-2.0 weights trained on `1B` tokens (with `3B` underway).
>
> **Goal on TRC:** Validate scaling laws from `150M → 1.5B` (chunkwise matmul Delta-STP implemented in JAX/Pallas or PyTorch/XLA) against compute-matched Transformers on `10B–50B` FineWeb-Edu + FineMath tokens, publishing all checkpoints, logs, and code under Apache-2.0.
>
> **Links:** `https://github.com/batteryphil/biobrain-hybrid` | `https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-1B`

---

## 3. Indie Compute Grants (Modal / Lambda / Hugging Face / Prime Intellect)

**Short Pitch:**
> Built a custom 3:1 `O(1)` STP + CA3 Attention hybrid LM with custom fused Triton kernels on a single 16 GB AMD GPU:
> - **248× / 103×** faster custom Triton fwd+bwd kernels (ROCm & CUDA compatible).
> - **Beat a matched 50M Transformer** on unseen 8-domain math (`76.7%` vs `70.0%`) with **4× smaller KV cache**.
> - **Full `50M @ 1B` open release** hits `44.6%` ARC-E, `66.0%` SciQ, `58.5%` PIQA, `31.2%` HellaSwag (`9.4×–11.4×` causal STP lesion proof).
>
> Looking for `$100–$1,500` in GPU credits to run **Gate 1 (`150M @ 10B` w/ chunkwise Delta-STP)** and **Gate 2 (`1.5B` Attention→STP transplant)** and release everything openly under Apache-2.0.
> GitHub: `https://github.com/batteryphil/biobrain-hybrid` | HF: `https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-1B`

---

## 4. Community Launch Post (`r/LocalLLaMA` / X / HF Blog)

**Title:** *I built a 50M hybrid LM (O(1) STP + Dual-Timescale Scan + 25% Attention) with custom Triton kernels on one 16 GB AMD RX 9060 XT — beat a matched Transformer on math (76.7% vs 70.0%) with 4× smaller KV cache [Apache-2.0]*

**Body:**
> Solo hobbyist here — wanted to test whether a bio-inspired 3:1 hybrid (`9` layers of `O(1)` vesicle-gated Short-Term Plasticity + dual-timescale exponential scan, `3` layers of RoPE attention) could hold its own against a standard Llama-style Transformer under strict parameter and token control.
>
> Everything was trained on a single **16 GB AMD RX 9060 XT (ROCm)** with custom fused Triton fwd+bwd kernels (CUDA-compatible too):
> - `dual_exp_scan`: `207.55 ms → 0.84 ms` (**248× faster**)
> - `stp_memory`: `171.60 ms → 1.66 ms` (**103× faster**)
> - `gamma_6tick` (spiking ablation): `48.66 ms → 1.16 ms` (**42× faster**)
>
> **Controlled 3-arm 50.38M test (±0.023% params, exact same 104.9M tokens, zero code):**
> - BioBrain v4 (6-tick discrete spiking): `46/120` (**38.3%**) unseen 8-domain math, `63.7%` silent neurons
> - Standard 12L Transformer (`27 KB/tok` KV): `84/120` (**70.0%**), Eng PPL `67.7`
> - **BioBrain-Hybrid 9:3 + SwiGLU (`6.75 KB/tok` KV, 4× smaller)**: **`92/120` (76.7%)**, tied Math PPL `1.249`!
>
> **Scaled to `1.00B` real tokens (`84.4%` FineWeb-Edu + `15.6%` FineMath-4plus, 9.6h on 1 GPU):**
> - `ARC-Easy`: **`44.57%`** | `SciQ (w/ sup)`: **`66.0%`** (`67.1%` norm) | `PIQA`: **`58.49%`** | `HellaSwag`: **`31.15%`** | `LAMBADA`: `16.38%`
> - Causal lesion (turning off STP with no retraining): PPL blows up **`9.4×–11.4×`**.
> - Stage 2 (`1B → 3B` fresh tokens w/ Cosmopedia-v2) is running right now!
>
> Code, exact JSON logs, and weights are all Apache-2.0:
> - GitHub: https://github.com/batteryphil/biobrain-hybrid
> - HuggingFace: https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-1B
>
> Happy to answer questions or take feedback — and if anyone has tips on AMD/TRC compute grants for scaling this to `150M` / `1.5B` transplant, I'm all ears!
