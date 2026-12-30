<p align="center">
  <img src="assets/banner.jpg" alt="BioBrain-Hybrid" width="100%"/>
</p>

# BioBrain-Hybrid

**A bio-inspired 3:1 hybrid language model (`O(1)` Short-Term Plasticity + Dual-Timescale Scan + CA3 Attention) with custom fused ROCm/CUDA Triton kernels and a 4× smaller KV cache.**

Developed solo on a single consumer **16 GB AMD Radeon RX 9060 XT (RDNA4)** — every benchmark below is strictly controlled, reproduced from real runs, and backed by raw JSON logs in [`results/`](results/).

- **Released Weights (Apache-2.0):**
  - [`batteryphil/Echo-1-150M-PRIMAL`](https://huggingface.co/batteryphil/Echo-1-150M-PRIMAL) *(latest experimental flagship — `148.71M` 2-pass looped 3:1 hybrid, `6.0 KB/tok` KV, `3.55B` tokens trained in shadowless `PRIMAL V3_Q8_0` across RX 9060 XT + salvaged PS5 APU `AMD BC-250` 37-shader Vulkan engine; Base Soup + raw BC-250 export + Replay-SFT)*
  - [`batteryphil/BioBrain-Hybrid-50M-3B`](https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-3B) *(`50.37M` params, `3.00B` real tokens)*
  - [`batteryphil/BioBrain-Hybrid-50M-1B`](https://huggingface.co/batteryphil/BioBrain-Hybrid-50M-1B) *(`1.00B` Stage 1 checkpoint)*
- **Companion Open-Source Quantization & Shadowless PRIMAL Stack (Apache-2.0):** [`github.com/batteryphil/PRIME-Quant`](https://github.com/batteryphil/PRIME-Quant)
- **Native PS5 APU (`AMD BC-250`) 37-Shader RADV Vulkan PRIMAL Trainer:** [`bc250_vulkan/`](bc250_vulkan/)
- **Scaling Blueprint (`50M → 150M → 1.5B → 7B`):** [`docs/SCALING_ROADMAP.md`](docs/SCALING_ROADMAP.md)
- **Compute Grants & Sponsorship Kit:** [`docs/GRANT_APPLICATIONS.md`](docs/GRANT_APPLICATIONS.md)

---

## Architecture Overview

Every 4-layer macro-block pairs **3 Bio-Recurrent layers** with **1 CA3 Hippocampal Attention layer**:

- **Bio-Recurrent Layer (75% of depth — `O(1)` state, 0 KV cache):**
  1. **Activity-Silent STP Working Memory** (`S_t = a · S_{t-1} + k_t (g_t √(1−a) v_t)ᵀ`): vesicle-gated associative synaptic matrix held in FP32 VGPRs inside a custom fused Triton kernel.
  2. **Dual-Timescale Causal Exponential Scan** (`h_fast`, `h_slow`): fast local dynamics + slow contextual trace via a custom fused Triton fwd+bwd scan.
  3. **Dual-Timescale Fused SwiGLU MLP**: routes `h_slow` to the gate branch and `h_fast` to the value branch (`fused_swiglu` Triton kernel).
- **CA3 Hippocampal Attention Layer (25% of depth — exact recall):**
  - Causal RoPE Multi-Head / GQA Attention via FlashAttention SDPA + Dual-Timescale Scan + Fused SwiGLU.

| Model Scale | Total Params | Layers (`Bio : CA3`) | KV Cache / Token (BF16) | vs Full Transformer |
|---|---:|:---:|---:|---:|
| **`50m` *(released)*** | `50.37M` | `9 : 3` | **`6.75 KB`** | **`4.0×` smaller** |
| **`loop_150m` (`Echo-1`, *released*)** | `148.71M` | `12 : 4` *(2-pass loop = `24` eff.)* | **`6.00 KB`** *(GQA)* | **`8.0×` smaller** |
| **`350m`** | `~350M` | `18 : 6` | **`12.0 KB`** *(GQA)* | **`8.0×` smaller** |
| **`7b` *(blueprint)*** | `~7.0B` | `24 : 8` | **`32.8 KB`** *(GQA)* | **`4.0×` smaller vs Llama-3-8B** |

*(Also ships the verified 6-tick Gamma-in-Theta TTFS spiking kernel `fused_gamma_6tick` and 2-tick Dale's-law LIF kernel `fused_point_lif_2tick` used in our controlled ablations.)*

---

## Verified Experimental Evidence

### 1. Custom Fused Triton Kernels (RX 9060 XT / RDNA4 / `gfx1200`)
Measured at `B=64, T=256, d=384` (fwd + bwd) — all 5 kernels pass exact FP32 fwd & bwd parity (`≤ 2.29e-5` max error):

| Kernel | Eager FP32 (ms) | Fused Triton BF16 (ms) | **Speedup** |
|---|---:|---:|---:|
| `fused_dual_exp_scan` | `207.55` | `0.836` | **`248.2×`** |
| `fused_stp_memory` | `171.60` | `1.663` | **`103.2×`** |
| `fused_gamma_6tick` | `48.66` | `1.164` | **`41.8×`** |
| `fused_point_lif_2tick` | `24.23` | `1.470` | **`16.5×`** |

### 2. Controlled 3-Arm `50.38M` Scientific Showdown (`±0.023%` params, exact same `104.86M` tokens)
All three arms used the exact same `SEED=42` batch stream (`70.3%` FineWeb-Edu + `29.7%` Pure Math, zero code), factorized `SmolLM2-135M` vocab (`49,152`), optimizer, LR schedule, and fused Triton + FlashAttention kernels:

| Model Arm | Params | KV Cache | Silence | Eng PPL ↓ | Math PPL ↓ | **Unseen 8-Domain Math (`n=120`) ↑** |
|---|---:|---:|---:|---:|---:|---:|
| **BioBrain v4 *(6-tick Gamma spiking)*** | `50,380,836` | **`6.75 KB/tok`** | `63.68%` | `86.07` | `1.276` | `46/120` (`38.33%`) |
| **Std Llama-Style Transformer *(12/12 attn)*** | `50,382,912` | `27.00 KB/tok` | `0.0%` | **`67.69`** | **`1.249`** | `84/120` (`70.00%`) |
| **BioBrain-Hybrid *(9:3 STP+CA3 + SwiGLU)*** | `50,369,304` | **`6.75 KB/tok`** | `0.0%` | `72.87` | **`1.249`** | **`92/120` (`76.67%`)** |

**Key findings:**
1. The **9:3 `O(1)` STP + DualExpScan + CA3 backbone beat a full 12-layer Transformer on unseen multi-step math (`76.67%` vs `70.00%`, `+8/120`)** and tied it on Math PPL (`1.249`), with a **4× smaller KV cache**.
2. Replacing dense SwiGLU with coarse 6-level discrete spiking alone cost `-38.3%` on exact arithmetic carries in exchange for `63.7%` true cortical silence.

### 3. `BioBrain-Hybrid-50M` 100%-Full-Split Benchmarks (`1.00B → 3.00B` Scaling, Zero Subsampling)
Stage 1 (`1.00B`, 9.64h): `84.4%` FineWeb-Edu + `15.6%` FineMath-4plus. Stage 2 (`+2.00B` fresh tokens, 19.31h): `75%` FineWeb-Edu + `15.6%` FineMath-4plus + `9.4%` Cosmopedia-v2. Every item in every official split evaluated (`results/hybrid_swiglu_50m_1B_full_eval.json`, `results/hybrid_swiglu_50m_3B_full_eval.json`):

| Model | Params | Tokens | **PIQA** (`1,838`) | **ARC-Easy** (`2,376`) | **SciQ** *(w/ sup, `1,000`)* | **HellaSwag** (`10,042`) | **LAMBADA** (`5,153`) | **WinoGrande** (`1,267`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BioBrain-Hybrid-50M` *(1.0B)* | `50.4M` | `1.0B` | `58.22%` | `44.49%` | `65.90%` *(67.1% n)* | `26.84%` *(norm)* | `16.34%` | `51.54%` |
| **`BioBrain-Hybrid-50M` *(3.0B)*** | **`50.4M`** | **`3.0B`** | **`59.79%`** | **`45.92%`** | **`68.20%`** *(67.7% n)* | **`27.35%`** | **`21.73%`** | `50.83%` |
| `Cerebras-GPT-111M` | `111M` | `2.2B` | `58.1%` | `34.9%` | `55.9%` | `27.2%` | `19.4%` | — |
| `Pythia-70M` | `70M` | `300B` | `59.5%` | `37.4%` | `60.1%` | *~27%* | `18.5%` | `51.1%` |
| `Pythia-160M` | `160M` | `300B` | `61.4%` | `43.2%` | — | `30.2%` | `33.0%` | `51.9%` |
| `GPT-2 Small` | `124M` | `~40B` | `62.1–62.9%` | `44.2%` | `73.3%` | `31.3–31.4%` | `31.0–32.6%` | `51.6%` |

Additional `1.0B → 3.0B` full-split metrics:
- **FineWeb-Edu Val PPL** (`524K`): `36.01 →` **`31.96`** (`-4.05`)
- **FineMath-4plus Val PPL** (`262K`): `13.03 →` **`11.58`** (`-1.45`)
- **WikiText-2 Test PPL** (`305K`, non-overlapping `1024`): `63.99 →` **`56.04`** (`-7.95`)
- **ARC-Challenge** (`1,172`): `23.38% → 23.55%` `acc_norm` (`18.17% → 18.34%` `acc`)
- **OpenBookQA** (`500`): `24.20% → 24.80%` `acc_norm` (`13.40% → 15.00%` `acc`)
- **BoolQ** (`3,270`): `48.01% → 49.11%` *(near 50% chance — expected at 50M)*
- **SciQ (no support)** (`1,000`): `48.20% → 48.40%` `acc` (`52.50% → 51.70%` `acc_norm`)

**Causal STP Lesion (`zero_stp=True`, keeping all 3 CA3 Attention layers intact, no retraining):**
- Dependence **nearly doubled** from `1.0B → 3.0B`, proving the `O(1)` synaptic memory is genuinely load-bearing:
  - FineWeb-Edu Val PPL: **`31.96 → 559.94` (`17.5×` worse; was `9.4×` at `1.0B`)**
  - FineMath-4plus Val PPL: **`11.58 → 223.11` (`19.3×` worse; was `11.4×` at `1.0B`)**
  - WikiText-2 Test PPL: **`56.04 → 989.46` (`17.7×` worse; was `10.1×` at `1.0B`)**

### 4. Exact `O(1)` Streaming CPU Inference (`BioBrain-Hybrid-50M`, Xeon Gold 6136, Zero GPU)
With our portable `O(1)` `BioHybridCache` (`77.0 tok/s` PyTorch, `3.42×` vs uncached `22.5 tok/s`) and single-persistent-OpenMP pure-C++ AVX-512 engine (`10` pinned cores, `1.05e-5` FP32 logit parity, `48/48` identical greedy tokens):
- **`FP32` (lossless, `192 MiB`, PPL `80.77`):** `58.8` (1c) / `204.6` (4c) / **`248.9–296.2 tok/s`** (10c)
- **`Q8_G32` (lossless, `54.5 MiB`, PPL `80.93`):** **`125.0`** (1c) / **`365.5`** (4c) / **`547.0 tok/s`** (10c, `516.7` at `ctx=512`!)
- **`P4_body + Q8_emb` (`36.4 MiB`, PPL `91.98`):** `119.5` (1c) / **`435.6`** (4c) / **`606.5 tok/s`** (10c, `568.7` at `ctx=512`!)
- **`P4_G32` all (`30.4 MiB`):** **`152.9`** (1c) / **`452.0`** (4c) / **`628.2 tok/s`** (10c, `587.9` at `ctx=512`!)

---

## Quickstart

```bash
git clone https://github.com/batteryphil/biobrain-hybrid.git
cd biobrain-hybrid
pip install -e ".[gpu,dev]"

# Generate from the released 3.0B HuggingFace checkpoint (O(1) cached, CPU or GPU)
python scripts/infer.py --hf-repo batteryphil/BioBrain-Hybrid-50M-3B \
  --prompt "The discovery of deep-sea hydrothermal vents revealed that"

# Reproduce the 100%-full-split 10-benchmark suite (zero subsampling)
python scripts/eval_benchmarks.py --hf-repo batteryphil/BioBrain-Hybrid-50M-3B \
  --out results/eval_3B_10bench.json

# Verify exact FP32 fwd+bwd parity & benchmark all 5 Triton kernels on your GPU
python scripts/bench_kernels.py

# Run pure-CPU unit tests
HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" pytest -q
```

---

## Scaling Bigger & Compute Sponsorship

This project is built completely independently on a single home workstation. With compute grants or sponsorship, we are ready to execute the 4-gate scaling plan in [`docs/SCALING_ROADMAP.md`](docs/SCALING_ROADMAP.md):

1. **`50M @ 3.00B` *(completed & released!)*:** Full `FineWeb-Edu + FineMath-4plus + Cosmopedia-v2` continuation (`17.5×–19.3×` causal STP dependence).
2. **`150M @ 10B` (`~$35–$45` cloud):** Upgrade to Chunkwise Tensor-Core **Delta-STP** + matched `150M` Transformer control.
3. **`1.5B` & `7B` Attention → STP Transplant (`~$500–$2,000`):** MOHAWK-style distillation of 24/32 attention layers in an open Apache-2.0 Transformer into `O(1)` Delta-STP for **4× smaller KV cache** (`128K` context on consumer 16 GB GPUs).

If you represent **AMD Developer Cloud, Google TRC, Hugging Face, Modal, Lambda, or an independent research lab** and would like to sponsor open-weight runs, open an issue or reach out via GitHub (`@batteryphil`). Ready-to-submit grant templates are in [`docs/GRANT_APPLICATIONS.md`](docs/GRANT_APPLICATIONS.md).

---

## Citation

```bibtex
@misc{batteryphil2026biobrainhybrid,
  author       = {Phil (batteryphil)},
  title        = {BioBrain-Hybrid: 3:1 O(1) Short-Term Plasticity and CA3 Attention Language Models with Fused ROCm/CUDA Triton Kernels},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/batteryphil/biobrain-hybrid}
}
```

## License
Apache-2.0 — free for research, modification, and commercial use with attribution.
