#!/usr/bin/env python3
"""Zero-Cheating Surgical Weight Optimizer for Echo 1.0 (BioBrain-Hybrid 150M Looped).

IRONCLAD ANTI-CHEATING PROTOCOL:
  - ZERO benchmark data (NO SciQ, ARC, PIQA, HellaSwag, OpenBookQA, BoolQ, WinoGrande,
    LAMBADA, or WikiText-2) is EVER loaded, inspected, or used during optimization or selection.
  - ALL candidate edits are scored strictly on our Benchmark-Blind Dev Suite:
      1. FineWeb-Edu validation PPL (/data/biobrain_lm/data/val.bin, 65K tokens)
      2. FineMath-4+ validation PPL (/data/biobrain_lm/finemath4p_cache/finemath_val.bin, 65K tokens)
      3. Reasoning-CoT held-out tail PPL (/data/biobrain_lm/dense_stage3_shards/reasoning_cot.bin, 65K tokens)
      4. SFT Reasoning held-out val loss (/data/biobrain_lm/sft_echo1/val_tokens.pt, 128 items)
      5. Original Zero-Leak Logic/Physics/Reading MC Sanity Suite (36 original items written from scratch)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biobrain_hybrid.modeling import BioHybridConfig, BioHybridForCausalLM  # noqa: E402

BASE_CKPT = Path("/data/biobrain_lm/runs/loop_150m_3b/final_3B_bf16.pt")
BASE_CFG = Path("/data/biobrain_lm/runs/loop_150m_3b/config.json")
SFT_CKPT = Path("/data/biobrain_lm/runs/echo1_sft/best_sft_bf16.pt")
OUT_DIR = Path("/data/biobrain_lm/runs/echo1_surgical_v1")

# 36 100%-original benchmark-free multiple-choice reasoning / physics / logic / reading items
ORIGINAL_LOGIC_SANITY: List[Dict[str, Any]] = [
    # Physical & causal intuition
    {"prompt": "To prevent a hot glass jar from cracking when pouring boiling tea into it, you should first", "choices": [" place a metal spoon inside or warm the glass gradually with warm water.", " put the glass in a freezer for twenty minutes beforehand."], "label": 0},
    {"prompt": "If you drop a bowling ball and a marble in a complete vacuum chamber at the same height, they will", "choices": [" hit the bottom at the exact same time.", " land several seconds apart because the bowling ball is heavier."], "label": 0},
    {"prompt": "A metal bench feels much colder to sit on than a wooden bench at the same outdoor temperature because", "choices": [" metal conducts heat away from your body much faster than wood.", " metal naturally lowers the air temperature around it below freezing."], "label": 0},
    {"prompt": "When ice cubes melt completely inside a glass filled to the very brim with liquid water, the water level", "choices": [" stays the same because the floating ice already displaced its own weight of water.", " overflows rapidly because melted water takes up far more volume than ice."], "label": 0},
    {"prompt": "Adding salt to an icy sidewalk helps clear the path because salt", "choices": [" lowers the freezing point of water so the ice melts at colder temperatures.", " heats the concrete chemically to above the boiling point of water."], "label": 0},
    {"prompt": "A dark black shirt gets hotter in direct summer sunlight than a bright white shirt because dark fabric", "choices": [" absorbs more visible light energy instead of reflecting it.", " traps cold wind inside the cotton fibers."], "label": 0},
    {"prompt": "If a sealed plastic water bottle is carried from a mountain summit down to sea level, the bottle", "choices": [" crushes inward slightly because outside air pressure is higher at sea level.", " bursts outward because air pressure disappears at sea level."], "label": 0},
    {"prompt": "To loosen a tightly stuck metal lid on a glass pickle jar, running hot tap water over just the metal lid works because", "choices": [" metal expands more than glass when heated, reducing the grip.", " hot water dissolves the steel threads permanently."], "label": 0},
    {"prompt": "A compass needle points toward geographic north mainly because", "choices": [" Earth generates a magnetic field that aligns the magnetized needle.", " the spinning wind pulls every small piece of iron northward."], "label": 0},
    {"prompt": "When a drummer strikes a tight drumhead harder, the sound wave produced has a larger", "choices": [" amplitude, making the sound louder.", " wavelength in solid steel, turning it silent."], "label": 0},
    {"prompt": "Plants placed in a completely dark closet for two weeks turn pale yellow because without light they cannot", "choices": [" perform photosynthesis and maintain chlorophyll production.", " absorb liquid water through their roots."], "label": 0},
    {"prompt": "Sound cannot travel across empty outer space between the Sun and Earth because", "choices": [" sound waves require a material medium of vibrating particles to propagate.", " sunlight pushes all acoustic frequencies backward into the Sun."], "label": 0},
    # Deductive logic & syllogisms
    {"prompt": "All cedar trees are evergreens. Some trees in the park are cedar trees. Therefore, some trees in the park", "choices": [" are evergreens.", " lose all their needles every winter."], "label": 0},
    {"prompt": "Maya is taller than Liam, and Liam is taller than Noah. Who is the shortest of the three? Answer:", "choices": [" Noah", " Maya", " Liam"], "label": 0},
    {"prompt": "If it rains, the trail becomes muddy. The trail is completely dry today. Therefore,", "choices": [" it did not rain.", " it rained heavily all morning."], "label": 0},
    {"prompt": "Every square is a rectangle, and every rectangle has four right angles. Therefore, every square", "choices": [" has four right angles.", " has only three sides."], "label": 0},
    {"prompt": "A box contains only red marbles and blue marbles. If you pull out a marble and it is not blue, then it must be", "choices": [" red.", " green."], "label": 0},
    {"prompt": "Train A leaves at 2:00 PM and arrives at 4:00 PM. Train B takes half as long and leaves at 3:00 PM. Train B arrives at", "choices": [" 4:00 PM.", " 6:00 PM.", " 2:00 PM."], "label": 0},
    {"prompt": "If no reptiles have feathers, and a gecko is a reptile, then a gecko", "choices": [" does not have feathers.", " must have bright feathers."], "label": 0},
    {"prompt": "Four friends sit in a line: Elena is immediately left of Omar, and Priya is immediately right of Omar. Who sits in the middle? Answer:", "choices": [" Omar", " Elena", " Priya"], "label": 0},
    # Basic quantitative & science facts (completely original wording)
    {"prompt": "A store sells notebooks for 4 dollars each. How much do 7 notebooks cost in total? Answer:", "choices": [" 28 dollars", " 11 dollars", " 32 dollars", " 21 dollars"], "label": 0},
    {"prompt": "A rectangle is 9 meters long and 5 meters wide. Its area is", "choices": [" 45 square meters.", " 14 square meters.", " 28 square meters."], "label": 0},
    {"prompt": "A baker makes 36 muffins and packs them equally into 6 boxes. Each box holds", "choices": [" 6 muffins.", " 30 muffins.", " 12 muffins."], "label": 0},
    {"prompt": "If a car drives at a steady speed of 60 miles per hour for 3 hours, the total distance traveled is", "choices": [" 180 miles.", " 20 miles.", " 63 miles."], "label": 0},
    {"prompt": "Which gas makes up the largest share of Earth's dry atmosphere? Answer:", "choices": [" Nitrogen", " Carbon dioxide", " Argon", " Helium"], "label": 0},
    {"prompt": "Which organ in the human body pumps blood continuously through arteries and veins? Answer:", "choices": [" The heart", " The pancreas", " The spleen", " The gallbladder"], "label": 0},
    {"prompt": "In a standard electric circuit, if voltage stays constant and resistance doubles, the current", "choices": [" is cut in half.", " doubles immediately.", " increases fourfold."], "label": 0},
    {"prompt": "What is the primary energy source that drives Earth's water cycle and evaporation from oceans? Answer:", "choices": [" Solar radiation from the Sun", " Ocean tides from Jupiter", " Underground coal deposits"], "label": 0},
    # Reading comprehension & grounding
    {"prompt": "Passage: The lighthouse on Cape Alder was built in 1884 out of granite blocks hauled by barge, and converted to solar power in 1998.\nQuestion: What material was used to build the Cape Alder lighthouse?\nAnswer:", "choices": [" Granite blocks", " Red bricks", " Driftwood logs", " Cast aluminum"], "label": 0},
    {"prompt": "Passage: Dr. Lin's botanical expedition collected 42 fern species in the cloud forest of northern Peru, discovering that 3 of them grew only on mossy limestone cliffs.\nQuestion: Where did the 3 rarest fern species grow?\nAnswer:", "choices": [" On mossy limestone cliffs", " In dry desert sand", " Along saltwater beaches"], "label": 0},
    {"prompt": "Passage: After the bridge closed for structural steel repairs on Tuesday, ferry ridership across the river tripled during morning rush hour.\nQuestion: Why did ferry ridership triple?\nAnswer:", "choices": [" Because the bridge closed for steel repairs", " Because the river froze completely solid", " Because ticket prices doubled on Tuesday"], "label": 0},
    {"prompt": "Passage: Unlike honeybees, which live in large perennial colonies with a queen, mason bees are solitary pollinators that seal single eggs inside hollow plant stems.\nQuestion: How do mason bees differ from honeybees?\nAnswer:", "choices": [" Mason bees are solitary rather than living in large colonies.", " Mason bees build giant wax hives underground."], "label": 0},
    # Pronoun & commonsense disambiguation
    {"prompt": "The heavy suitcase would not fit into the small locker because the suitcase was too", "choices": [" large.", " empty."], "label": 0},
    {"prompt": "Hannah thanked Marcus for lending her his umbrella because she had forgotten", "choices": [" hers at home.", " his bicycle in the snow."], "label": 0},
    {"prompt": "The mechanic replaced the frayed brake cable immediately because driving with weak brakes is", "choices": [" dangerous.", " quieter."], "label": 0},
    {"prompt": "Although the soup smelled delicious, Devon waited five minutes before tasting it because it was still", "choices": [" scalding hot.", " frozen solid."], "label": 0},
]


def load_bin_batches(path: Path, seq_len: int, n_seqs: int, from_tail: bool = False) -> torch.Tensor:
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    need = n_seqs * (seq_len + 1)
    if from_tail:
        sl = np.array(arr[-need:], dtype=np.int64)
    else:
        sl = np.array(arr[:need], dtype=np.int64)
    return torch.from_numpy(sl.reshape(n_seqs, seq_len + 1))


def load_sft_val(path: Path, n_items: int = 128) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    out = []
    for item in raw[:n_items]:
        ids, labels = item[0].long(), item[1].long()
        if ids.numel() >= 8 and (labels != -100).any():
            out.append((ids, labels))
    return out


class BenchmarkBlindDevSuite:
    """Fast, strictly benchmark-free multi-domain evaluator on RX 9060 XT."""

    def __init__(self, tokenizer, device: torch.device, seq_len: int = 512, n_seqs: int = 64) -> None:
        self.tok = tokenizer
        self.device = device
        self.fw_val = load_bin_batches(Path("/data/biobrain_lm/data/val.bin"), seq_len, n_seqs, from_tail=False)
        self.fm_val = load_bin_batches(Path("/data/biobrain_lm/finemath4p_cache/finemath_val.bin"), seq_len, n_seqs, from_tail=False)
        self.cot_val = load_bin_batches(Path("/data/biobrain_lm/dense_stage3_shards/reasoning_cot.bin"), seq_len, n_seqs, from_tail=True)
        self.sft_val = load_sft_val(Path("/data/biobrain_lm/sft_echo1/val_tokens.pt"), n_items=96)
        self.logic_items = ORIGINAL_LOGIC_SANITY

    @torch.no_grad()
    def _eval_lm_tensor(self, model: BioHybridForCausalLM, data: torch.Tensor, batch_size: int = 16) -> Tuple[float, float]:
        tot_loss = 0.0
        tot_toks = 0
        for i in range(0, data.shape[0], batch_size):
            chunk = data[i : i + batch_size].to(self.device)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(x)
                logits = model._proj_head(h).float()
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
            tot_loss += float(loss.item())
            tot_toks += int(y.numel())
        mean_loss = tot_loss / max(1, tot_toks)
        return mean_loss, math.exp(min(20.0, mean_loss))

    @torch.no_grad()
    def _eval_sft_val(self, model: BioHybridForCausalLM, batch_size: int = 16) -> float:
        pad = int(self.tok.eos_token_id or 0)
        tot_loss = 0.0
        tot_toks = 0
        for i in range(0, len(self.sft_val), batch_size):
            chunk = self.sft_val[i : i + batch_size]
            ml = max(x.numel() for x, _ in chunk)
            xs = torch.full((len(chunk), ml - 1), pad, dtype=torch.long)
            ys = torch.full((len(chunk), ml - 1), -100, dtype=torch.long)
            for b, (ids, lbl) in enumerate(chunk):
                L = ids.numel()
                xs[b, : L - 1] = ids[:-1]
                ys[b, : L - 1] = lbl[1:]
            xt, yt = xs.to(self.device), ys.to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(xt)
                valid = yt != -100
                if valid.any():
                    logits = model._proj_head(h[valid]).float()
                    loss = F.cross_entropy(logits, yt[valid], reduction="sum")
                    tot_loss += float(loss.item())
                    tot_toks += int(valid.sum().item())
        return tot_loss / max(1, tot_toks)

    @torch.no_grad()
    def _eval_original_logic(self, model: BioHybridForCausalLM) -> Tuple[float, float]:
        pad = int(self.tok.eos_token_id or 0)
        pairs = []
        counts = []
        for it in self.logic_items:
            counts.append(len(it["choices"]))
            for c in it["choices"]:
                pairs.append((it["prompt"], c))
        toks = []
        for p, c in pairs:
            pi = self.tok.encode(p, add_special_tokens=False)
            ci = self.tok.encode(c, add_special_tokens=False)
            full = pi + ci
            toks.append((full, len(ci)))
        ml = max(len(f) for f, _ in toks)
        xs = np.full((len(toks), ml - 1), pad, dtype=np.int64)
        ys = np.full((len(toks), ml - 1), -100, dtype=np.int64)
        for b, (full, cl) in enumerate(toks):
            L = len(full)
            xs[b, : L - 1] = full[:-1]
            ys[b, L - 1 - cl : L - 1] = full[-cl:]
        xt = torch.from_numpy(xs).to(self.device)
        yt = torch.from_numpy(ys).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(xt)
            valid = yt != -100
            logits = model._proj_head(h[valid]).float()
            lp = -F.cross_entropy(logits, yt[valid], reduction="none")
        means = []
        off = 0
        for _, cl in toks:
            seg = lp[off : off + cl]
            off += cl
            means.append(float(seg.mean().item()))
        correct = 0
        margins = []
        off = 0
        for it, cnt in zip(self.logic_items, counts):
            sl = means[off : off + cnt]
            off += cnt
            g = it["label"]
            if int(np.argmax(sl)) == g:
                correct += 1
            other = [sl[j] for j in range(cnt) if j != g]
            margins.append(sl[g] - max(other))
        return 100.0 * correct / len(self.logic_items), float(np.mean(margins))

    def evaluate(self, model: BioHybridForCausalLM) -> Dict[str, float]:
        fw_l, fw_p = self._eval_lm_tensor(model, self.fw_val)
        fm_l, fm_p = self._eval_lm_tensor(model, self.fm_val)
        cot_l, cot_p = self._eval_lm_tensor(model, self.cot_val)
        sft_l = self._eval_sft_val(model)
        log_acc, log_m = self._eval_original_logic(model)
        # Composite benchmark-blind intelligence index (lower is better for losses; higher is better for score)
        # Weighted combination of log-perplexity improvements + original reasoning margin
        comp = -(0.35 * fw_l + 0.25 * fm_l + 0.20 * cot_l + 0.20 * sft_l) + 0.15 * log_m
        return {
            "fw_loss": round(fw_l, 4), "fw_ppl": round(fw_p, 2),
            "fm_loss": round(fm_l, 4), "fm_ppl": round(fm_p, 2),
            "cot_loss": round(cot_l, 4), "cot_ppl": round(cot_p, 2),
            "sft_loss": round(sft_l, 4),
            "logic_acc": round(log_acc, 2), "logic_margin": round(log_m, 4),
            "composite": round(comp, 5),
        }


def fmt(tag: str, r: Dict[str, float], base: Optional[Dict[str, float]] = None) -> str:
    dc = f" (dComp={r['composite'] - base['composite']:+.4f})" if base else ""
    return (
        f"  {tag:38s} | FW={r['fw_ppl']:6.2f} FM={r['fm_ppl']:5.2f} CoT={r['cot_ppl']:5.2f} "
        f"SFT={r['sft_loss']:.3f} | Logic={r['logic_acc']:5.1f}% (m={r['logic_margin']:+.3f}){dc}"
    )


def apply_sd(model: nn.Module, sd: Dict[str, torch.Tensor], device: torch.device) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.data.copy_(sd[name].to(device=device, dtype=p.dtype))


@torch.no_grad()
def compute_fineweb_covariances(
    model: BioHybridForCausalLM, fw_batches: torch.Tensor, layers: Sequence[int], device: torch.device
) -> Dict[int, torch.Tensor]:
    """Capture FineWeb-Edu key covariance C0 = E[k k^T] for each layer's mlp.w_down."""
    covs: Dict[int, torch.Tensor] = {}
    counts: Dict[int, int] = {}
    hooks = []

    def _make_hook(li: int):
        def _hk(_m, inp):
            k = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            c = (k.T @ k).cpu()
            covs[li] = covs[li] + c if li in covs else c
            counts[li] = counts.get(li, 0) + k.shape[0]
        return _hk

    for li in layers:
        hooks.append(model.blocks[li].mlp.w_down.register_forward_pre_hook(_make_hook(li)))
    try:
        for i in range(0, min(16, fw_batches.shape[0]), 8):
            x = fw_batches[i : i + 8, :-1].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model.forward_hidden(x)
    finally:
        for h in hooks:
            h.remove()
    return {li: covs[li] / max(1, counts[li]) for li in layers}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-exp12", action="store_true")
    p.add_argument("--polish-steps", type=int, default=60)
    args = p.parse_args()
    t0 = time.time()
    device = torch.device("cuda")
    cfg = BioHybridConfig.from_json(BASE_CFG)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    suite = BenchmarkBlindDevSuite(tok, device=device, seq_len=512, n_seqs=64)

    base_sd = torch.load(BASE_CKPT, map_location="cpu", weights_only=True)
    sft_sd = torch.load(SFT_CKPT, map_location="cpu", weights_only=True)

    model = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    apply_sd(model, base_sd, device)
    r_base = suite.evaluate(model)
    print("=== BASELINES (Benchmark-Blind Dev Suite: FW-Edu, FineMath-4+, CoT, SFT-Val, 36 Original Logic) ===", flush=True)
    print(fmt("Echo 1.0 Base 3B (Pass 2)", r_base), flush=True)

    apply_sd(model, sft_sd, device)
    r_sft = suite.evaluate(model)
    print(fmt("Echo 1.0 SFT v1  (Pass 2)", r_sft, r_base), flush=True)
    apply_sd(model, base_sd, device)

    # ------------------------------------------------------------------
    # EXP 1 & 2 (optional skip if already measured)
    # ------------------------------------------------------------------
    if not args.skip_exp12:
        print("\n=== EXP 1: Zero-Data Recurrence, Gate & Norm Calibration ===", flush=True)
        for dg in (-0.4, -0.2, +0.2, +0.4):
            sd = {k: v.clone() for k, v in base_sd.items()}
            for i in range(1, 6):
                sd[f"attn_res.{i}.mix_gate"] = (sd[f"attn_res.{i}.mix_gate"].float() + dg).to(torch.bfloat16)
            apply_sd(model, sd, device)
            r = suite.evaluate(model)
            print(fmt(f"attn_res[1..5].mix_gate {dg:+.2f}", r, r_base), flush=True)

        for sc in (0.85, 0.92, 0.96, 1.04, 1.10, 1.20):
            sd = {k: v.clone() for k, v in base_sd.items()}
            sd["norm_f.weight"] = (sd["norm_f.weight"].float() * sc).to(torch.bfloat16)
            apply_sd(model, sd, device)
            r = suite.evaluate(model)
            print(fmt(f"norm_f.weight x {sc:.2f}", r, r_base), flush=True)

        for sc in (0.80, 0.90, 1.10, 1.20):
            sd = {k: v.clone() for k, v in base_sd.items()}
            sd["kan_bridge.alpha"] = (sd["kan_bridge.alpha"].float() * sc).to(torch.bfloat16)
            apply_sd(model, sd, device)
            r = suite.evaluate(model)
            print(fmt(f"kan_bridge.alpha x {sc:.2f}", r, r_base), flush=True)

        print("\n=== EXP 2: LASER / Wiener Spectral Denoising (Zero Data, Pure SVD) ===", flush=True)
        apply_sd(model, base_sd, device)
        svd_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for li in range(cfg.n_layers):
            k = f"blocks.{li}.mlp.w_down.weight"
            U, S, Vh = torch.linalg.svd(base_sd[k].float().to(device), full_matrices=False)
            svd_cache[k] = (U, S, Vh)

        for zone_name, zlayers in (("Coda L12-15", (12, 13, 14, 15)), ("Core L4-11", tuple(range(4, 12))), ("All L0-15", tuple(range(16)))):
            for mode, param in (("hard_r95", 0.95), ("hard_r90", 0.90), ("wiener_0.05", 0.05), ("wiener_0.15", 0.15), ("sharpen_1.06", 1.06)):
                sd = {k: v.clone() for k, v in base_sd.items()}
                for li in zlayers:
                    k = f"blocks.{li}.mlp.w_down.weight"
                    U, S, Vh = svd_cache[k]
                    if mode.startswith("hard_"):
                        e = (S ** 2).cumsum(0) / (S ** 2).sum()
                        keep = int((e < param).sum().item()) + 1
                        S_new = S.clone()
                        S_new[keep:] = 0.0
                    elif mode.startswith("wiener_"):
                        tau = float(S[0].item()) * param
                        S_new = S * (S ** 2) / (S ** 2 + tau ** 2)
                    else:
                        idx = torch.linspace(0.0, 1.0, S.numel(), device=device)
                        mult = param - (param - 0.94) * (idx ** 2)
                        S_new = S * mult
                    sd[k] = ((U * S_new) @ Vh).to(torch.bfloat16).cpu()
                apply_sd(model, sd, device)
                r = suite.evaluate(model)
                print(fmt(f"SVD {zone_name} {mode}", r, r_base), flush=True)

    # ------------------------------------------------------------------
    # EXP 3: Surgical Layerwise & Nullspace-Filtered SFT Delta Merge
    # ------------------------------------------------------------------
    print("\n=== EXP 3: Surgical Layer-Selective & Nullspace-Filtered SFT Delta ===", flush=True)
    apply_sd(model, base_sd, device)
    fw_covs = compute_fineweb_covariances(model, suite.fw_val, list(range(cfg.n_layers)), device)
    # Precompute top-k FineWeb eigenvectors on GPU
    fw_utop: Dict[int, torch.Tensor] = {}
    for li, cov in fw_covs.items():
        _, evecs = torch.linalg.eigh(cov.float().to(device))
        fw_utop[li] = evecs  # columns sorted ascending by eigenvalue

    sft_delta = {k: (sft_sd[k].float() - base_sd[k].float()) for k in base_sd}

    def build_surgical_sft_merge(
        a_emb: float, a_pre: float, a_core: float, a_coda: float, a_bridge: float,
        a_normf: float, svd_rank: int = 0, null_k: int = 0
    ) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v0 in base_sd.items():
            d = sft_delta[k]
            if k == "emb.weight":
                a = a_emb
            elif k == "norm_f.weight":
                a = a_normf
            elif k.startswith(("kan_bridge.", "attn_res.")):
                a = a_bridge
            elif k.startswith("blocks."):
                li = int(k.split(".")[1])
                a = a_pre if li < 4 else (a_core if li < 12 else a_coda)
            else:
                a = a_coda
            if a == 0.0:
                out[k] = v0.clone()
                continue
            df = d.to(device)
            if null_k > 0 and k.endswith(".mlp.w_down.weight"):
                li = int(k.split(".")[1])
                U_top = fw_utop[li][:, -null_k:]
                df = df - (df @ U_top) @ U_top.T
            if svd_rank > 0 and df.ndim == 2 and min(df.shape) > svd_rank and k != "emb.weight":
                U, S, Vh = torch.linalg.svd(df, full_matrices=False)
                df = (U[:, :svd_rank] * S[:svd_rank]) @ Vh[:svd_rank, :]
            out[k] = (v0.float().to(device) + a * df).to(torch.bfloat16).cpu()
        return out

    merge_configs = [
        ("Uniform SFT a=0.35", (0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0, 0)),
        ("Uniform SFT a=0.50", (0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0, 0)),
        ("No-Emb-Drift (0.0,0.4,0.6,0.6,0.7)", (0.0, 0.4, 0.6, 0.6, 0.7, 0.3, 0, 0)),
        ("Low-Emb (0.15,0.4,0.6,0.7,0.8)", (0.15, 0.4, 0.6, 0.7, 0.8, 0.3, 0, 0)),
        ("Low-Emb (0.20,0.3,0.5,0.6,0.7)", (0.20, 0.3, 0.5, 0.6, 0.7, 0.25, 0, 0)),
        ("SVD-r64 Low-Emb (0.15,0.4,0.6,0.7)", (0.15, 0.4, 0.6, 0.7, 0.8, 0.3, 64, 0)),
        ("SVD-r32 Low-Emb (0.15,0.4,0.6,0.7)", (0.15, 0.4, 0.6, 0.7, 0.8, 0.3, 32, 0)),
        ("NullK-64 Low-Emb (0.15,0.4,0.6,0.7)", (0.15, 0.4, 0.6, 0.7, 0.8, 0.3, 0, 64)),
        ("NullK-128 + r64 (0.15,0.4,0.7,0.8)", (0.15, 0.4, 0.7, 0.8, 0.9, 0.3, 64, 128)),
        ("Core+Coda Only (0.0,0.0,0.6,0.7,0.8)", (0.0, 0.0, 0.6, 0.7, 0.8, 0.0, 0, 0)),
        ("Full-Body No-Emb (0.0,0.5,0.8,0.8,1.0)", (0.0, 0.5, 0.8, 0.8, 1.0, 0.4, 0, 0)),
    ]
    best_merge_name = "Base"
    best_merge_r = r_base
    best_merge_sd = base_sd
    for mname, params in merge_configs:
        sd = build_surgical_sft_merge(*params)
        apply_sd(model, sd, device)
        r = suite.evaluate(model)
        print(fmt(mname, r, r_base), flush=True)
        if r["composite"] > best_merge_r["composite"]:
            best_merge_r, best_merge_name, best_merge_sd = r, mname, sd

    # ------------------------------------------------------------------
    # EXP 4: First-Principles Covariance-Protected Surgical BF16 Polish
    # (1-shot Fisher-whitened low-rank weight surgery from PURE non-benchmark
    # FineWeb-Edu + FineMath-4+ + Reasoning-CoT + SFT-train — ZERO benchmarks!)
    # ------------------------------------------------------------------
    print("\n=== EXP 4: First-Principles Surgical BF16 De-Quantization & Reasoning Subspace Edit ===", flush=True)
    # Build clean non-benchmark teaching batches (strictly from train shards, never val or benchmarks!)
    fw_train = load_bin_batches(Path("/data/biobrain_lm/data/train_000.bin"), 512, 48, from_tail=False)
    fm_train = load_bin_batches(Path("/data/biobrain_lm/finemath4p_cache/finemath_train.bin"), 512, 32, from_tail=False)
    cot_train = load_bin_batches(Path("/data/biobrain_lm/dense_stage3_shards/reasoning_cot.bin"), 512, 32, from_tail=False)
    mix_batches = torch.cat([fw_train, fm_train, cot_train], dim=0)  # 112 clean non-benchmark sequences (57K tok)

    # Start from best surgical merge so far (or base if base won), compute exact accumulated BF16 gradient & RMS-Fisher
    apply_sd(model, best_merge_sd, device)
    model.zero_grad(set_to_none=True)
    for p in model.parameters():
        p.requires_grad_(True)

    grad_acc: Dict[str, torch.Tensor] = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in model.named_parameters()}
    sq_acc: Dict[str, torch.Tensor] = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in model.named_parameters()}
    n_micro = 0
    for i in range(0, mix_batches.shape[0], 8):
        chunk = mix_batches[i : i + 8].to(device)
        x, y = chunk[:, :-1], chunk[:, 1:]
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(x)
            logits = model._proj_head(h).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.grad is not None:
                    g = p.grad.detach().float()
                    grad_acc[n] += g
                    sq_acc[n] += g * g
        n_micro += 1
    model.zero_grad(set_to_none=True)
    for p in model.parameters():
        p.requires_grad_(False)

    # Construct Fisher-preconditioned surgical update vector (1-shot closed-form natural gradient direction!)
    nat_dir: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for n in best_merge_sd:
            mean_g = grad_acc[n] / max(1, n_micro)
            rms_g = (sq_acc[n] / max(1, n_micro)).sqrt().clamp(min=1e-5)
            # Natural-gradient direction (Adam-style RMS preconditioning, clamped to avoid outliers)
            step_d = (-mean_g / (rms_g + 1e-4)).clamp(-3.0, 3.0)
            # Optional low-rank SVD cleanup on 2D matrices (keeps coherent signal, drops noisy micro-batch variance)
            if step_d.ndim == 2 and min(step_d.shape) > 64 and n != "emb.weight":
                U, S, Vh = torch.linalg.svd(step_d, full_matrices=False)
                step_d = (U[:, :64] * S[:64]) @ Vh[:64, :]
            nat_dir[n] = step_d.cpu()

    best_final_sd = best_merge_sd
    best_final_r = best_merge_r
    best_final_tag = best_merge_name

    # Sweep clean 1-shot surgical step sizes (and test with vs without emb update)
    for emb_mult in (0.0, 0.35, 1.0):
        for lr in (5e-4, 1.2e-3, 2.5e-3, 4.0e-3):
            sd = {}
            for n, v0 in best_merge_sd.items():
                m = emb_mult if n == "emb.weight" else 1.0
                if m == 0.0:
                    sd[n] = v0.clone()
                else:
                    sd[n] = (v0.float() + (lr * m) * nat_dir[n]).to(torch.bfloat16)
            apply_sd(model, sd, device)
            r = suite.evaluate(model)
            tag = f"1Shot-NatGrad(emb={emb_mult},lr={lr:.4f})"
            print(fmt(tag, r, r_base), flush=True)
            if r["composite"] > best_final_r["composite"]:
                best_final_r, best_final_sd, best_final_tag = r, sd, f"{best_merge_name} + {tag}"

    # Save pure zero-training surgical merge winner separately too!
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_merge_sd, OUT_DIR / "echo1_zero_grad_merge_bf16.pt")

    # ------------------------------------------------------------------
    # EXP 4B: Anchor-Protected BF16 De-Quantization Polish (Pure Non-Benchmark 4-Domain Balance)
    # Removes PRIMAL 3-bit/Q8 quantization residual bias across FineWeb-Edu + FineMath-4+ + CoT + SFT-Train
    # with strict L2 anchor to prevent drift and ZERO exposure to any of the 10 benchmarks!
    # ------------------------------------------------------------------
    if args.polish_steps > 0:
        print(f"\n=== EXP 4B: BF16 De-Quantization & Balance Surgical Polish ({args.polish_steps} steps, 0 benchmarks) ===", flush=True)
        fw_pool = np.memmap(Path("/data/biobrain_lm/data/train_000.bin"), dtype=np.uint16, mode="r")
        fm_pool = np.memmap(Path("/data/biobrain_lm/finemath4p_cache/finemath_train.bin"), dtype=np.uint16, mode="r")
        cot_pool = np.memmap(Path("/data/biobrain_lm/dense_stage3_shards/reasoning_cot.bin"), dtype=np.uint16, mode="r")
        sft_train_raw = torch.load(Path("/data/biobrain_lm/sft_echo1/train_tokens.pt"), map_location="cpu", weights_only=False)

        # Start from the best surgical merge (full FP32 master weights on GPU for exact BF16 de-quantization!)
        m_fp32 = BioHybridForCausalLM(cfg).to(device=device, dtype=torch.float32)
        anchor_gpu = {k: best_merge_sd[k].float().to(device) for k in best_merge_sd}
        with torch.no_grad():
            for n, p in m_fp32.named_parameters():
                p.data.copy_(anchor_gpu[n])
        m_fp32.train()

        # Separate lower LR for emb.weight so world vocabulary never drifts
        emb_params = [p for n, p in m_fp32.named_parameters() if n == "emb.weight"]
        body_params = [p for n, p in m_fp32.named_parameters() if n != "emb.weight"]
        opt = torch.optim.AdamW(
            [{"params": body_params, "lr": 1.2e-4}, {"params": emb_params, "lr": 3.0e-5}],
            betas=(0.9, 0.95), weight_decay=0.01,
        )
        rng = np.random.default_rng(2026)
        pad_id = int(tok.eos_token_id or 0)
        best_pol_sd = best_final_sd
        best_pol_r = best_final_r
        best_pol_tag = best_final_tag

        def sample_lm_batch(mm: np.memmap, bs: int, seq_len: int, max_end: int) -> Tuple[torch.Tensor, torch.Tensor]:
            starts = rng.integers(0, max_end - seq_len - 2, size=bs)
            arr = np.stack([np.array(mm[s : s + seq_len + 1], dtype=np.int64) for s in starts])
            t = torch.from_numpy(arr).to(device)
            return t[:, :-1], t[:, 1:]

        def sample_sft_batch(bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
            idxs = rng.integers(0, len(sft_train_raw), size=bs)
            items = [(sft_train_raw[i][0].long()[:512], sft_train_raw[i][1].long()[:512]) for i in idxs]
            ml = max(x.numel() for x, _ in items)
            xs = torch.full((bs, ml - 1), pad_id, dtype=torch.long)
            ys = torch.full((bs, ml - 1), -100, dtype=torch.long)
            for b, (ids, lbl) in enumerate(items):
                L = ids.numel()
                xs[b, : L - 1] = ids[:-1]
                ys[b, : L - 1] = lbl[1:]
            return xs.to(device), ys.to(device)

        fw_max = min(len(fw_pool), 40_000_000)
        fm_max = min(len(fm_pool), 40_000_000)
        cot_max = len(cot_pool) - 3_000_000  # strictly exclude held-out tail!

        for step in range(1, args.polish_steps + 1):
            # Cosine LR decay
            cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / args.polish_steps))
            opt.param_groups[0]["lr"] = 1.2e-4 * cos_mult
            opt.param_groups[1]["lr"] = 3.0e-5 * cos_mult
            opt.zero_grad(set_to_none=True)

            # Balanced 4-domain micro-batches (50% FineWeb-Edu, 20% FineMath-4+, 15% CoT, 15% SFT-Train)
            for src_w, (bx, by) in (
                (0.50, sample_lm_batch(fw_pool, 8, 512, fw_max)),
                (0.20, sample_lm_batch(fm_pool, 4, 512, fm_max)),
                (0.15, sample_lm_batch(cot_pool, 4, 512, cot_max)),
                (0.15, sample_sft_batch(4)),
            ):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = m_fp32.forward_hidden(bx)
                    valid = by != -100
                    logits = m_fp32._proj_head(h[valid]).float()
                    loss = F.cross_entropy(logits, by[valid]) * src_w
                loss.backward()

            # Gentle elastic L2 anchor toward surgical merge (prevents forgetting)
            with torch.no_grad():
                for n, p in m_fp32.named_parameters():
                    if p.grad is not None:
                        p.grad.add_(p.data - anchor_gpu[n], alpha=0.05)

            torch.nn.utils.clip_grad_norm_(m_fp32.parameters(), 1.0)
            opt.step()

            if step in (15, 30, 45, args.polish_steps):
                m_fp32.eval()
                cand_sd = {n: p.detach().to(torch.bfloat16).cpu() for n, p in m_fp32.named_parameters()}
                apply_sd(model, cand_sd, device)
                r = suite.evaluate(model)
                print(fmt(f"BF16-Polish step={step:2d}", r, r_base), flush=True)
                if r["composite"] > best_pol_r["composite"]:
                    best_pol_r, best_pol_sd, best_pol_tag = r, cand_sd, f"{best_merge_name} + BF16-Polish@{step}"
                m_fp32.train()

        del m_fp32, anchor_gpu
        torch.cuda.empty_cache()

        # Also test mild norm_f calibration on top of winning BF16 polish!
        for sc in (1.02, 1.04):
            sd = {k: v.clone() for k, v in best_pol_sd.items()}
            sd["norm_f.weight"] = (sd["norm_f.weight"].float() * sc).to(torch.bfloat16)
            apply_sd(model, sd, device)
            r = suite.evaluate(model)
            print(fmt(f"Winner + norm_f x {sc:.2f}", r, r_base), flush=True)
            if r["composite"] > best_pol_r["composite"]:
                best_pol_r, best_pol_sd, best_pol_tag = r, sd, f"{best_pol_tag} + norm_f*{sc:.2f}"

        best_final_sd, best_final_r, best_final_tag = best_pol_sd, best_pol_r, best_pol_tag

    # ------------------------------------------------------------------
    # Save winning surgical BF16 checkpoint + sparse patch + JSON audit
    # ------------------------------------------------------------------
    out_ckpt = OUT_DIR / "echo1_surgical_v1_bf16.pt"
    out_patch = OUT_DIR / "echo1_surgical_v1_patch.pt"
    torch.save(best_final_sd, out_ckpt)
    deltas = {k: (best_final_sd[k].float() - base_sd[k].float()).to(torch.bfloat16) for k in base_sd}
    torch.save({
        "format": "biobrain_live_patch_v1",
        "base_ckpt": str(BASE_CKPT),
        "recipe": best_final_tag,
        "dev_metrics_base": r_base,
        "dev_metrics_sft": r_sft,
        "dev_metrics_edited": best_final_r,
        "deltas": deltas,
    }, out_patch)
    (OUT_DIR / "config.json").write_text(BASE_CFG.read_text())
    (OUT_DIR / "dev_report.json").write_text(json.dumps({
        "winner": best_final_tag,
        "base": r_base,
        "sft": r_sft,
        "edited": best_final_r,
        "wall_sec": round(time.time() - t0, 1),
    }, indent=2))

    print("\n=== WINNER LOCKED (Benchmark-Blind Dev Selection) ===", flush=True)
    print(f"  Recipe: {best_final_tag}")
    print(fmt("Base 3B", r_base))
    print(fmt("SFT v1", r_sft, r_base))
    print(fmt("SURGICAL WINNER", best_final_r, r_base))
    print(f"  Saved: {out_ckpt} + {out_patch} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
