# Echo-1 1B (`loop_1b`) AdamW + Infinite HF Streaming on Google Colab Implementation Plan

> **For Antigravity:** Execute this plan task-by-task using test-driven development (TDD), verifying every unit test and smoke test before committing or launching cloud compute.

**Goal:** Scale Phil's `Echo-1` (`BioBrain-Hybrid`) 2-pass looped 3:1 hybrid architecture cleanly from `148.71M` to **`1.007B` parameters** (`1.55B` effective active params via 2-pass loop, `16.0 KB/tok` KV cache), replacing `PRIMAL` with fused **AdamW** while keeping every architectural component and loss term identical, fed by an **infinite (>1.7T-token) ungated HuggingFace streaming pipeline** built for multi-session Google Colab **H100 / A100 (1,000 CUs/mo)** training.

**Architecture:** Exact 3:1 Bio-Recurrent (`O(1)` STP `48 × 32` + Dual-Timescale Scan + SwiGLU) : CA3 GQA Attention (`16` Q / `4` KV, `head_dim=128`) backbone across `20` physical layers (`32` effective layers via 2-pass recurrent trunk over `layers 4..15`), FastKAN recurrence bridge (`rank=384, grid=8`), Block Attention Residuals (`block_size=4`), `logit_softcap=30.0`, tied `49,152` SmolLM2 embeddings, `(0.15, 0.85)` Pass-1/Pass-2 CE loss (`aux_subsample=0.125`), and VICReg JEPA auxiliary (`λ=0.025`). Optimizer is pure fused `AdamW` with a Colab-friendly **Warmup–Stable–Decay (WSD)** schedule and full stream-cursor checkpointing to Google Drive + async HuggingFace Hub milestone pushes.

**Tech Stack:** PyTorch 2.x (BF16 autocast + FP32 master AdamW `fused=True`), Triton (portable kernels in `biobrain_hybrid/kernels.py`), HuggingFace `datasets` (`streaming=True`, resumable `state_dict()`), `huggingface_hub`, Google Colab H100/A100 (`googlecolab/colab-mcp` optional bridge).

---

## Architecture & Compute Budget Specification (Verified Exact Numbers)

### 1. Exact `loop_1b` Preset (Measured Directly via `BioHybridForCausalLM.count_params()`)

| Spec | `Echo-1 150M` (`loop_150m`) | **`Echo-1 1B` (`loop_1b`)** | Why This Exact Shape |
|---|---:|---:|---|
| **Total Parameters** | `148.71M` | **`1,007.10M` (`1.007B`)** | `906.43M` body + `100.66M` tied embeddings |
| **Effective Active Params / Tok** | `204.2M` | **`1,551.0M` (`1.55B`)** | 12-layer trunk (`layers 4..15`) runs 2 passes |
| **Physical → Effective Layers** | `16 → 24` (`loop 4..12`) | **`20 → 32` (`loop 4..16`)** | Symmetric `4` preamble + `12` trunk + `4` coda (all ÷4 for `BlockAttnRes`) |
| **CA3 Attention Layers (3:1)** | `(3, 7, 11, 15)` | **`(3, 7, 11, 15, 19)`** | Exact 75% zero-KV Bio-Recurrent / 25% CA3 |
| **`d_model` / `emb_dim`** | `768` | **`2048`** | Tied embeddings (`vocab_size=49152`, SmolLM2 tokenizer) |
| **`ffn_bio` / `ffn_ca3`** | `2304` | **`5376`** | `2.625×` SwiGLU, multiple of 256 for H100 Tensor Cores |
| **CA3 GQA Heads (`head_dim`)** | `12 Q / 4 KV` (`64`) | **`16 Q / 4 KV` (`128`)** | 4:1 GQA + FlashAttention/H100 optimal `head_dim=128` |
| **STP Synaptic Memory** | `16 × 32` | **`48 × 32`** | Exact `stp_dk=32` match to `BLOCK_K=32` in `kernels.py:L319` |
| **FastKAN Recurrence Bridge** | `rank=192, grid=8` | **`rank=384, grid=8`** | Zero-init identity start (`biobrain_hybrid/loop_bridge.py`) |
| **BlockAttnRes & Softcap** | `block=4, softcap=30.0` | **`block=4, softcap=30.0`** | 100% identical to Echo-1 150M |
| **Max Context / BF16 KV Cache** | `2048` / `6.0 KB/tok` | **`4096` / `16.0 KB/tok`** | `4×–8×` smaller KV cache than standard 1B–1.5B Transformers |

### 2. Everything Identical Except PRIMAL → AdamW

| Component | Echo-1 150M (PRIMAL) | **Echo-1 1B (AdamW)** |
|---|---|---|
| Backbone / Kernels / Bridge / AttnRes / Softcap | `BioHybridForCausalLM` + Triton | **100% Identical** |
| Multi-Pass CE Loss | `0.85 * L_p2 + 0.15 * L_p1` (`aux_subsample=0.125`) | **100% Identical** |
| VICReg JEPA Auxiliary | `λ=0.025`, `start=1500`, `warmup=1000`, `anneal=0.15`, `horizons=(4,8)`, `tap="post_coda"` | **100% Identical** |
| 3-Stage Curriculum Weights | `S1_foundation` (0–60%) → `S2_stem_code` (60–85%) → `S3_reasoning_anneal` (85–100%) | **100% Identical** (or `--stage-override` during open-ended WSD plateau) |
| Tokenizer | `HuggingFaceTB/SmolLM2-135M` (`49,152` vocab) | **100% Identical** |
| **Optimizer** | Shadowless `PRIMAL V3_Q8_0` | **Fused `AdamW`** (`betas=(0.9, 0.95)`, `eps=1e-8`, `wd=0.1` on 2D+ weights / `0.0` on norms, biases, embeddings, 1D decays; `grad_clip=1.0`; `lr_max=3.0e-4` WSD schedule) |

### 3. Infinite Multi-Trillion-Token Open HuggingFace Dataset (All Live-Verified Ungated!)

Every dataset below was live-tested with `datasets.load_dataset(..., streaming=True)` (zero gating, zero auth failure, **`> 1.7 TRILLION` real tokens**):

| Domain Pool | Primary + Overflow HF Streams (`streaming=True`) | Total Scale | Text Extractor |
|---|---|---:|---|
| **`fineweb`** | `HuggingFaceFW/fineweb-edu` (`default`, **1.3T tok**) → overflow `HuggingFaceFW/fineweb` (`sample-350BT`, **350B tok**) | **`1.65T` tok** | `ex["text"]` |
| **`cosmopedia`** | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | **`28B` tok** | `ex["text"]` |
| **`finemath`** | `HuggingFaceTB/finemath` (`finemath-4plus`, **10B**) → overflow `HuggingFaceTB/finemath` (`finemath-3plus`, **34B**) | **`44B` tok** | `ex["text"]` |
| **`code`** | Interleaved `nvidia/OpenCodeInstruct` (`5M` unit-tested solutions) + `m-a-p/CodeFeedback-Filtered-Instruction` + `ise-uiuc/Magicoder-Evol-Instruct-110K` | **`~4.5B` tok** *(auto-epoch-shuffle wrap if exhausted)* | `User/Assistant` formatted |
| **`reasoning`** | Interleaved `AI-MO/NuminaMath-CoT` (`860K`) + `open-r1/OpenR1-Math-220k` + `HuggingFaceTB/smoltalk` (`all`) + `bespokelabs/Bespoke-Stratos-17k` | **`~2.5B` tok** *(auto-epoch-shuffle wrap if exhausted)* | `Problem/Solution` or `messages` formatted |

- **Zero Eval Contamination:** First `128` docs from `fineweb-edu` and `finemath-4plus` are carved into fixed, deterministic held-out `val_fineweb` and `val_finemath` buffers (`256 × 2048` = `524K` tokens) before training starts (`skip(128)` on train iterators).
- **Zero Repetition Across Colab Resumes:** Exact HF `IterableDataset.state_dict()` (shard index + row cursor + pack buffer remainder + epoch counter per domain) is serialized inside `latest.pt` so resuming after a 24-hour Colab disconnect continues on the **exact next unseen token**.

### 4. Colab 1,000 CU / Month Compute & VRAM Estimate (Honest Projections — Benchmark Step 1 Live!)

- **VRAM on 80 GB H100 / A100 (`loop_1b`):**
  - Static: `1.007B` FP32 weights (`4.03 GB`) + AdamW FP32 `m`/`v` (`8.06 GB`) + grads (`4.03 GB`) + BF16 autocast weights (`2.01 GB`) ≈ **`18.1 GB`**.
  - Activations (`seq_len=2048`, `micro_bs=16`, `checkpoint_mode="pass0"`): **`~24–30 GB`** → **Total Peak ≈ `42–48 GB / 80 GB`** (wide headroom!).
  - Effective global batch: `micro_bs=16 × grad_accum=8 × seq_len=2048` = **`262,144` tokens/step** (`~3,815` steps per `1.0B` tokens).
- **Expected Throughput & Token Budget per 1,000 CUs/month (to be verified live in Task 4):**
  - **H100 80 GB (~18 CU/hr → ~55 hrs/mo):** With `1.55B` effective active params/tok (`~10.7 GFLOPs/tok` incl. `pass0` ckpt) at realistic `~35–40%` MFU (`~350–400 TFLOPS`), expect **`~33,000–40,000 tok/s`** ≈ **`~125–145M tok/hr`** → **`~7.0–8.0B` real tokens per 1,000-CU month** (and `~20B` tokens = full Chinchilla-optimal for 1B across ~2.5 months, or faster with `torch.compile`!).
  - **A100 80 GB (~7–12 CU/hr → ~80–145 hrs/mo):** Lower wall-clock speed (`~11–13k tok/s`, `~42M tok/hr`), yielding `~3.5–6.0B` tok/mo — **H100 is both ~3× faster AND ~1.5× more tokens per CU** for `loop_1b`.
  - **Milestone Checkpoints:** Save `latest.pt` to Google Drive every `500` steps (`~131M` tokens, every ~55 min) and push clean BF16 weights (`~2.0 GB`) to `batteryphil/Echo-1-1B-AdamW` on HuggingFace at every `1.0B` tokens (`1B, 2B, 3B, 5B, 7.5B, 10B, 15B, 20B`).

---

## Bite-Sized Implementation Tasks

### Task 1: Add Verified `loop_1b` Preset to `BioHybridConfig` (TDD)

**Files:**
- Modify: `biobrain_hybrid/modeling.py:80-105`
- Create: `tests/test_loop_1b.py`

**Step 1: Write failing unit tests for `loop_1b`**
Create `tests/test_loop_1b.py` verifying:
- `BioHybridConfig.from_preset("loop_1b")` (and alias `"loop1b"`): `n_layers=20`, `ca3_layers=(3,7,11,15,19)`, `d_model=2048`, `ffn_bio=5376`, `n_heads_ca3=16`, `kv_heads_ca3=4`, `stp_heads=48`, `stp_dk=32`, `loop_start=4`, `loop_end=16`, `loop_passes=2`, `bridge_rank=384`, `bridge_grid=8`, `use_attn_res=True`, `attn_res_block_size=4`, `logit_softcap=30.0`, `max_seq_len=4096`.
- Exact parameter count (`1_005_000_000 <= total <= 1_010_000_000`) and exact BF16 KV cache (`16 * 1024` bytes/tok = `16.0 KB/tok`).
- Scaled-down 20L `loop_1b`-topology micro-model forward/step cache parity (`max_diff < 1e-3`), `checkpoint_mode="pass0"` backward gradients across all params (`0` NaN/Inf, `0` missing grads), and causal `zero_stp=True` sensitivity.

**Step 2: Run test to verify it fails**
```bash
HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" pytest tests/test_loop_1b.py -v
```
Expected: `FAIL` with `ValueError: Unknown preset 'loop_1b'`.

**Step 3: Add `loop_1b` preset in `biobrain_hybrid/modeling.py`**
```python
        if key in ("loop_1b", "loop1b"):
            return cls(
                vocab_size=49152, emb_dim=2048, d_model=2048, n_layers=20,
                ca3_layers=(3, 7, 11, 15, 19), n_heads_ca3=16, kv_heads_ca3=4,
                stp_heads=48, stp_dk=32, ffn_bio=5376, ffn_ca3=5376, max_seq_len=4096,
                tied_embeddings=True,
                loop_start=4, loop_end=16, loop_passes=2,
                use_kan_bridge=True, bridge_rank=384, bridge_grid=8,
                use_attn_res=True, attn_res_block_size=4, logit_softcap=30.0,
            )
```
Update the `ValueError` message on L104 to include `loop_1b`.

**Step 4: Run test suite (new + existing tests)**
```bash
HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" pytest tests/test_loop_1b.py tests/test_loop_300m.py tests/test_model_and_presets.py -v
```
Expected: All tests `PASS`.

**Step 5: Commit**
```bash
git add biobrain_hybrid/modeling.py tests/test_loop_1b.py
git commit -m "feat: add loop_1b (1.007B, 20L->32eff, 16KB/tok KV) Echo-1 preset"
```

---

### Task 2: Build Infinite Resumable 5-Domain HuggingFace Streaming Packer (TDD)

**Files:**
- Create: `biobrain_hybrid/infinite_stream.py`
- Create: `tests/test_infinite_stream.py`

**Design of `biobrain_hybrid/infinite_stream.py`:**
1. **`DomainStreamSpec` & `DEFAULT_INFINITE_POOLS`**: Declarative registry of the 5 live-verified ungated HuggingFace streaming pools (`fineweb`, `cosmopedia`, `finemath`, `code`, `reasoning`) with ordered primary + overflow datasets and per-dataset text formatters.
2. **`_ResumableDomainPacker`**:
   - Streams documents from a domain's dataset chain (`streaming=True`), tokenizes with `HuggingFaceTB/SmolLM2-135M`, appends `eos_token_id`, packs into exact `(seq_len + 1)` token chunks (`x = chunk[:-1], y = chunk[1:]`, zero padding waste).
   - **Auto-wrap on EOF:** If a smaller domain (`code`/`reasoning`) finishes all datasets in its chain, increments `epoch`, reshuffles with `seed + epoch * 7919`, and seamlessly restarts — **guaranteed infinite**.
   - **Network resilience:** Exponential backoff retry (`5` attempts, `2s → 32s`) on transient HuggingFace Hub 429/502/ReadTimeout errors, rebuilding the iterator from saved `state_dict()`.
   - **Exact resumability:** `state_dict()` / `load_state_dict()` saves `{ds_idx, epoch, ds_state_dict, docs_seen, token_buf}` so Colab disconnects resume at the exact document/token position.
3. **`InfiniteEchoDataLoader`**:
   - Manages all 5 domain packers + dynamic stage weights (`set_weights(stage_w)` without restarting streams!).
   - Background prefetch worker (`threading.Thread` + `queue.Queue(maxsize=32)`) keeps GPU fed at >100K tok/s with zero Python tokenization stalls.
   - `build_fixed_val_buffers(val_seqs=128, seq_len=2048)` extracts deterministic held-out `fineweb` + `finemath` validation tensors from the first `skip_val_docs` docs (strictly skipped by training streams).

**Step 1: Write unit tests (`tests/test_infinite_stream.py`)**
- Test with synthetic offline mock iterables (fast, zero network flakiness):
  - Exact packing of variable-length docs into `(B, T)` `(x, y)` pairs with `y[:, :-1] == x[:, 1:]`.
  - Infinite auto-wrap across multiple epochs when a finite mock stream hits `StopIteration`.
  - Exact `state_dict()` → restore parity: resuming mid-stream yields the exact same next 4 batches as an uninterrupted stream.
  - Dynamic stage-weight switching (`S1 → S2 → S3`) changes domain sampling proportions without dropping queued buffers.
- Optional `@pytest.mark.network` test pulling 1 real batch from `fineweb` + `finemath` live streams.

**Step 2–4:** Run `pytest tests/test_infinite_stream.py -v` (fail → implement → pass).

**Step 5: Commit**
```bash
git add biobrain_hybrid/infinite_stream.py tests/test_infinite_stream.py
git commit -m "feat: add resumable infinite 5-domain HuggingFace streaming token packer"
```

---

### Task 3: Build Echo-1 1B Pure AdamW Trainer (`scripts/train_echo1_1b_adamw.py`) (TDD)

**Files:**
- Create: `scripts/train_echo1_1b_adamw.py`
- Create: `tests/test_train_echo1_1b_smoke.py`

**Exact Feature Parity with `train_loop150m_primal.py` (Minus PRIMAL, Plus AdamW & Colab Cloud Durability):**
1. **Model & Precision:**
   - Instantiates `BioHybridConfig.from_preset(args.preset)` (default `"loop_1b"`), FP32 master weights on GPU with `torch.amp.autocast("cuda", dtype=torch.bfloat16)` and configurable `--checkpoint-mode` (default `"pass0"`, options `"none"|"pass0"|"pass"|"block"`).
   - Optional `--compile` flag (`torch.compile(model, mode="default")` benchmarked live in Task 4 before enabling in production).
2. **Fused AdamW + WSD Schedule:**
   - Decay param group (`wd=0.1` for 2D+ linear weights excluding embeddings) + no-decay param group (`wd=0.0` for `emb`, `norm`, `bias`, 1D scan/decay params, `kan_bridge` scalars, `attn_res` scalars).
   - `torch.optim.AdamW(..., lr=args.lr_max, betas=(0.9, 0.95), eps=1e-8, fused=True)` + `clip_grad_norm_(1.0)`.
   - `--schedule {wsd,cosine}` (default **`wsd`** for open-ended multi-session Colab scaling: linear warmup `--warmup 2000` → flat plateau at `lr_max=3e-4` → optional cosine cooldown triggered via `--cooldown-from <ckpt> --cooldown-steps <N>` to `lr_min=1.5e-5`).
3. **Exact Echo-1 Losses:**
   - Multi-pass CE: `0.85 * l_p2 + 0.15 * l_p1` with `aux_subsample=0.125` (stride=8).
   - VICReg JEPA: `HybridJEPAPredictor(cfg.d_model, JEPAConfig(mode="vicreg", horizons=(4,8), proj_dim=256, n_anchors=512, temperature=0.07, ema_decay=0.995, tap="post_coda"))`, separate fused AdamW (`betas=(0.9,0.95), wd=0.01`), exact `_jepa_lambda_at(step, ...)` schedule (`λ=0.025`, `start=1500`, `warmup=1000`, `anneal=0.15`).
   - Exact 3-stage curriculum `_stage_and_weights(progress)` (plus `--stage-mode {auto,s1,s2,s3}` so WSD plateau users can hold S1/S2 as long as they want before triggering S3 cooldown!).
4. **Colab-Proof Checkpointing & Live Telemetry:**
   - Atomic save (`latest.pt` = model, opt, jepa, jepa_opt, step, tokens_seen, best_ppl, rng_state, stream_state_dict) every `--save-every 500` steps to `--out-dir` (e.g. `/content/drive/MyDrive/echo1_1b`).
   - Clean BF16 weights-only export (`model_bf16.pt` + `config.json` + `metrics.jsonl`) at every `--milestone-toks` (`1B, 2B, 3B, 5B, 7.5B, 10B, 15B, 20B`), with optional non-blocking background upload to `--hf-repo batteryphil/Echo-1-1B-AdamW` (`private=True` by default until Phil decides to publish!).
   - Clean `SIGINT`/`SIGTERM` graceful emergency checkpoint trap so Colab preemption saves progress cleanly.

**Step 1: Write smoke test (`tests/test_train_echo1_1b_smoke.py`)**
- Runs `train_echo1_1b_adamw.py` for 4 steps on a tiny `BioHybridConfig` with mock offline streams: verifies finite decreasing loss, Pass-1 + Pass-2 + JEPA gradients flowing, exact `latest.pt` save, exact `--resume` continuation for 4 more steps (`step == 8`), and clean `model_bf16.pt` milestone export.

**Step 2–4:** Run `pytest tests/test_train_echo1_1b_smoke.py -v` (fail → implement → pass).

**Step 5: Commit**
```bash
git add scripts/train_echo1_1b_adamw.py tests/test_train_echo1_1b_smoke.py
git commit -m "feat: add pure fused AdamW Echo-1 1B trainer with WSD, JEPA, and infinite HF streaming"
```

---

### Task 4: Build 1-Click Colab H100/A100 Notebook + Optional `colab-mcp` Setup

**Files:**
- Create: `notebooks/echo1_1b_colab_h100.ipynb`

**Notebook Cells (Zero Manual Tinkering Required):**
1. **Cell 1 — Hardware & Unit Check:** Prints GPU model (`H100 80GB` / `A100 80GB`), VRAM, PyTorch + Triton versions, and checks Google Drive mount (`/content/drive/MyDrive/echo1_1b`).
2. **Cell 2 — Install Repo & Auth:** Clones/pulls `https://github.com/batteryphil/biobrain-hybrid.git`, installs `datasets huggingface_hub transformers`, reads `HF_TOKEN` safely from **Colab Secrets** (`google.colab.userdata.get('HF_TOKEN')` — never hardcoded!).
3. **Cell 3 — CUDA Triton Kernel Parity & Speed Calibration (`~60s`, ~0.3 CUs):**
   - Runs `biobrain_hybrid.kernels.verify_and_bench_kernels()` on NVIDIA H100/A100 to verify `0` numerical drift between Triton and PyTorch reference ops!
   - Runs a **10-step live benchmark** of `loop_1b` (`micro_bs=16, seq_len=2048, checkpoint_mode="pass0"` vs `"none"` vs `--compile`) and prints exact measured `tok/s`, peak VRAM GB, and exact projected `Billion tokens per 1,000 CUs`!
4. **Cell 4 — Launch / Resume Infinite Echo-1 1B AdamW Training:**
   - Runs `scripts/train_echo1_1b_adamw.py --preset loop_1b --resume --out-dir /content/drive/MyDrive/echo1_1b --hf-repo batteryphil/Echo-1-1B-AdamW ...` with **Colab Background Execution** enabled (runs hands-free up to 24h per session!).
5. **Cell 5 — Live Eval & Sample Generation:** Runs `scripts/eval_benchmarks.py` (same exact 10-benchmark full-split harness as Echo-1 150M!) + causal `Pass-1 vs Pass-2` & `zero_stp` ablations on any milestone checkpoint!

**Step 1–3:** Generate notebook JSON, validate with `nbformat` / JSON syntax + cell smoke checks, and commit.

---

### Task 5: Push to GitHub & Run 15-CU Live H100 Calibration Gate Before Full Burn

1. Run full local CPU pytest suite across all `biobrain-hybrid` tests (`0` failures).
2. Push clean commits to `https://github.com/batteryphil/biobrain-hybrid`.
3. **(Optional) Wire `googlecolab/colab-mcp` into Antigravity** so I can drive the Colab H100 notebook directly from this workstation.
4. **Live Calibration Gate (~15 CUs / ~50 min on Colab H100):**
   - Verify Triton CUDA parity (`verify_and_bench_kernels`), real measured `tok/s`, real peak VRAM, zero streaming stalls, and first `~130M`-token loss curve (`val_p2_ppl` dropping cleanly + `latest.pt` Drive resume verified!).
   - Only once real H100 numbers are verified, turn on **24-hour Background Execution** and let `Echo-1 1B` cruise smoothly across `1B → 3B → 5B → 7.5B+` tokens!

---

## Risks & Mitigations
- **Colab 24h session limit / disconnect:** Mitigated by `save_every=500` atomic checkpoints to Google Drive containing exact HF stream `state_dict()` + async HF Hub milestone backup + `SIGTERM` trap.
- **HF streaming HTTP 429 / socket drops during long 24h runs:** Mitigated by exponential retry + re-seek from saved `state_dict()` + `HF_TOKEN` auth header (higher HF Hub rate limits!).
- **Custom Triton STP/Scan kernels on NVIDIA Hopper (H100) vs RDNA4:** `kernels.py` uses pure portable Triton (`BLOCK_D=64`, `BLOCK_K=32`), verified immediately in Cell 3 (`verify_and_bench_kernels`) before burning any training CUs.
- **LR instability at 1B scale with 2-pass loop:** Mitigated by `logit_softcap=30.0`, zero-init `FastKANRecurrenceBridge`, `2,000`-step warmup to conservative `lr_max=3.0e-4`, `grad_clip=1.0`, and WSD schedule.
