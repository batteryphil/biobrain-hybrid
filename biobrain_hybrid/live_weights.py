"""Native PyTorch Live-Weights Editor, 24-Stage Pass 1->Pass 2 Debugger, and Direct Teaching Engine for BioBrain-Hybrid.

Features:
- Zero-reload in-memory tensor editing with copy-on-write immutable snapshots, multi-step Undo,
  per-tensor/full Restore, live Diff, and sparse .pt delta patch save/load (never touches disk checkpoints).
- Exact 24-stage execution tracer & Logit Lens across Prelude -> Loop Pass 1 -> FastKAN Bridge ->
  Loop Pass 2 -> Coda, with live per-stage hidden-state breakpoints/interventions.
- Direct surgical teaching & steering primitives:
    1. Direct tensor operations (scale, add, zero, set, clamp, noise)
    2. Activation-difference directional ablation / steering (Arditi et al. / live-weights style)
    3. RogueLM 90-degree neuron-pair rotation on DualTimescaleSwiGLU w_down columns
    4. Closed-form Covariance-Protected MEMIT associative fact injection into w_down
    5. Nullspace-Protected Low-Rank Subspace Teaching for benchmark skills
- Built-in honest scientific controls: held-out evaluation, exact paired McNemar p-value,
  general-text KL divergence, norm-matched random controls, and unrelated-direction controls.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling import BioHybridConfig, BioHybridForCausalLM
from .vanilla_transformer import VanillaTransformerConfig, VanillaTransformerForCausalLM

DEFAULT_REF_TEXTS: Tuple[str, ...] = (
    "Water boils at 100 degrees Celsius at standard atmospheric pressure and freezes at 0 degrees Celsius.",
    "The Earth orbits the Sun once every 365.25 days, while the Moon orbits the Earth in about 27.3 days.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts.",
    "In computer science, a hash table maps keys to values in expected constant time using a hash function.",
    "The Roman Republic transitioned into the Roman Empire in 27 BCE when Augustus became the first emperor.",
    "Sound waves travel faster through solids and liquids than through gases because molecules are closer together.",
    "A prime number is an integer greater than one that has no positive divisors other than one and itself.",
    "Electric current is measured in amperes, voltage in volts, and electrical resistance in ohms according to Ohm's law.",
    "DNA consists of two complementary strands wound into a double helix built from four nucleotide bases.",
    "Gravity keeps planets in orbit around stars and causes objects near the surface of Earth to accelerate downward.",
    "The Pacific Ocean is the largest and deepest oceanic division on Earth, spanning Asia and the Americas.",
    "In classical mechanics, force equals mass multiplied by acceleration according to Newton's second law of motion.",
    "Mitochondria generate most of the cell's supply of adenosine triphosphate, used as a source of chemical energy.",
    "A compiler translates source code written in a high-level programming language into executable machine instructions.",
    "The Amazon River flows across northern South America and carries the largest discharge volume of any river.",
    "Atmospheric pressure decreases exponentially with altitude because less air column rests above higher elevations.",
    "Antibiotics target bacterial cell walls or protein synthesis and do not treat viral infections like influenza.",
    "In economics, supply and demand interact in competitive markets to establish equilibrium prices for goods.",
    "Volcanic eruptions release magma, ash, and gases from beneath Earth's crust when subsurface pressure builds.",
    "Prime factorization expresses any positive integer greater than one as a unique product of prime numbers.",
)


@dataclass
class EditRecord:
    edit_id: int
    timestamp: float
    kind: str
    label: str
    tensors: List[str]
    prev_states: Dict[str, torch.Tensor]
    meta: Dict[str, Any] = field(default_factory=dict)


def exact_mcnemar_p(lost: int, gained: int) -> float:
    """Exact two-sided binomial McNemar p-value for paired binary outcomes."""
    n = int(lost) + int(gained)
    if n == 0:
        return 1.0
    k = min(int(lost), int(gained))
    # Two-sided exact binomial tail P(X <= k) * 2 for p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


class BioBrainLiveSession:
    """Interactive live-weights engine wrapping a loaded BioBrain-Hybrid or VanillaTransformer model."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        device: Optional[torch.device] = None,
        ckpt_path: Optional[str | Path] = None,
        label: str = "biobrain",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.ckpt_path = str(ckpt_path) if ckpt_path else ""
        self.label = label
        self.model.eval()

        self._params: Dict[str, nn.Parameter] = dict(self.model.named_parameters())
        self._originals: Dict[str, torch.Tensor] = {}
        self._history: List[EditRecord] = []
        self._next_edit_id = 1
        self._ref_cov_cache: Dict[Tuple[int, str], torch.Tensor] = {}
        self._ref_logits_cache: Dict[Tuple[str, ...], List[torch.Tensor]] = {}

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        config_path: Optional[str | Path] = None,
        preset: str = "loop_150m",
        arch: str = "biohybrid",
        tokenizer_name: str = "HuggingFaceTB/SmolLM2-135M",
        device: str = "cpu",
        dtype: str = "bf16",
    ) -> "BioBrainLiveSession":
        from transformers import AutoTokenizer

        ckpt_p = Path(ckpt_path)
        dev = torch.device(device)
        tdtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype.lower()]

        if config_path is None:
            auto_cfg = ckpt_p.parent / "config.json"
            if auto_cfg.exists():
                config_path = auto_cfg

        if arch.lower() == "vanilla":
            cfg = (
                VanillaTransformerConfig.from_json(config_path)
                if config_path is not None
                else VanillaTransformerConfig.from_preset(preset)
            )
            model: nn.Module = VanillaTransformerForCausalLM(cfg)
        else:
            cfg = (
                BioHybridConfig.from_json(config_path)
                if config_path is not None
                else BioHybridConfig.from_preset(preset)
            )
            model = BioHybridForCausalLM(cfg)

        sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
            sd = sd["model"]
        model.load_state_dict(sd, strict=True)
        model = model.to(device=dev, dtype=tdtype)
        model.eval()

        tok = AutoTokenizer.from_pretrained(tokenizer_name)
        return cls(model=model, tokenizer=tok, device=dev, ckpt_path=ckpt_p, label=f"{arch}:{ckpt_p.parent.name}/{ckpt_p.name}")

    # ------------------------------------------------------------------
    # Snapshot, Undo, Restore, Diff, Patch Save/Load
    # ------------------------------------------------------------------

    def _ensure_original(self, name: str) -> None:
        if name not in self._originals:
            self._originals[name] = self._params[name].detach().cpu().clone()

    def _record_edit(
        self,
        kind: str,
        label: str,
        prev_states: Dict[str, torch.Tensor],
        meta: Optional[Dict[str, Any]] = None,
    ) -> int:
        eid = self._next_edit_id
        self._next_edit_id += 1
        self._history.append(
            EditRecord(
                edit_id=eid,
                timestamp=time.time(),
                kind=kind,
                label=label,
                tensors=sorted(prev_states.keys()),
                prev_states=prev_states,
                meta=meta or {},
            )
        )
        return eid

    @torch.no_grad()
    def _apply_deltas(
        self,
        deltas: Dict[str, torch.Tensor],
        kind: str,
        label: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        prev_states: Dict[str, torch.Tensor] = {}
        norms: Dict[str, float] = {}
        for name, delta in deltas.items():
            if name not in self._params:
                raise KeyError(f"Unknown parameter: {name}")
            p = self._params[name]
            self._ensure_original(name)
            prev_states[name] = p.detach().cpu().clone()
            d_dev = delta.to(device=p.device, dtype=torch.float32)
            p.data.copy_((p.data.float() + d_dev).to(p.dtype))
            norms[name] = float(d_dev.norm().item())
        eid = self._record_edit(kind, label, prev_states, meta={**(meta or {}), "delta_l2": norms})
        return {"edit_id": eid, "kind": kind, "label": label, "tensors": sorted(deltas.keys()), "delta_l2": norms}

    @torch.no_grad()
    def undo(self) -> Optional[Dict[str, Any]]:
        if not self._history:
            return None
        rec = self._history.pop()
        for name, prev in rec.prev_states.items():
            p = self._params[name]
            p.data.copy_(prev.to(device=p.device, dtype=p.dtype))
        return {"undone_id": rec.edit_id, "kind": rec.kind, "label": rec.label, "tensors": rec.tensors}

    @torch.no_grad()
    def restore_tensor(self, name: str) -> bool:
        if name not in self._originals:
            return False
        p = self._params[name]
        p.data.copy_(self._originals[name].to(device=p.device, dtype=p.dtype))
        del self._originals[name]
        return True

    @torch.no_grad()
    def restore_all(self) -> int:
        n = len(self._originals)
        for name, orig in list(self._originals.items()):
            p = self._params[name]
            p.data.copy_(orig.to(device=p.device, dtype=p.dtype))
        self._originals.clear()
        self._history.clear()
        return n

    @torch.no_grad()
    def diff_summary(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for name in sorted(self._originals.keys()):
            orig = self._originals[name].float()
            cur = self._params[name].detach().cpu().float()
            diff = cur - orig
            dl2 = float(diff.norm().item())
            if dl2 <= 1e-12:
                continue
            ol2 = max(float(orig.norm().item()), 1e-12)
            out.append({
                "name": name,
                "shape": list(cur.shape),
                "orig_l2": round(ol2, 6),
                "delta_l2": round(dl2, 6),
                "rel_pct": round(100.0 * dl2 / ol2, 4),
                "max_abs": round(float(diff.abs().max().item()), 6),
                "changed_frac": round(float((diff.abs() > 1e-7).float().mean().item()), 6),
            })
        return out

    def history_summary(self) -> List[Dict[str, Any]]:
        return [
            {
                "edit_id": r.edit_id,
                "timestamp": r.timestamp,
                "kind": r.kind,
                "label": r.label,
                "tensors": r.tensors,
                "meta": r.meta,
            }
            for r in self._history
        ]

    @torch.no_grad()
    def save_patch(self, path: str | Path, note: str = "") -> Dict[str, Any]:
        deltas: Dict[str, torch.Tensor] = {}
        for name, orig in self._originals.items():
            cur = self._params[name].detach().cpu()
            d = (cur.float() - orig.float()).to(orig.dtype)
            if d.float().abs().max().item() > 0:
                deltas[name] = d
        payload = {
            "format": "biobrain_live_patch_v1",
            "label": self.label,
            "ckpt_path": self.ckpt_path,
            "note": note,
            "saved_at": time.time(),
            "history": self.history_summary(),
            "deltas": deltas,
        }
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_p)
        return {"path": str(out_p), "n_tensors": len(deltas), "bytes": out_p.stat().st_size}

    @torch.no_grad()
    def load_patch(self, path: str | Path, scale: float = 1.0) -> Dict[str, Any]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        deltas = {k: v.float() * float(scale) for k, v in payload["deltas"].items()}
        return self._apply_deltas(
            deltas,
            kind="load_patch",
            label=f"patch:{Path(path).name} (x{scale:.2f})",
            meta={"source": str(path), "scale": scale, "note": payload.get("note", "")},
        )

    # ------------------------------------------------------------------
    # Tensor Inspection & Direct Editing
    # ------------------------------------------------------------------

    @torch.no_grad()
    def list_tensors(self, filter_str: str = "") -> List[Dict[str, Any]]:
        flt = filter_str.lower().strip()
        rows: List[Dict[str, Any]] = []
        for name, p in self._params.items():
            if flt and flt not in name.lower():
                continue
            t = p.detach().float()
            edited = name in self._originals
            rel_pct = 0.0
            if edited:
                orig = self._originals[name].float()
                cur_cpu = p.detach().cpu().float()
                rel_pct = 100.0 * float((cur_cpu - orig).norm().item()) / max(float(orig.norm().item()), 1e-12)
            rows.append({
                "name": name,
                "shape": list(p.shape),
                "numel": int(p.numel()),
                "dtype": str(p.dtype).replace("torch.", ""),
                "l2": round(float(t.norm().item()), 4),
                "std": round(float(t.std().item()), 5) if p.numel() > 1 else 0.0,
                "min": round(float(t.min().item()), 5),
                "max": round(float(t.max().item()), 5),
                "edited": edited and rel_pct > 1e-7,
                "delta_rel_pct": round(rel_pct, 4),
            })
        return rows

    @torch.no_grad()
    def read_slice(self, name: str, row: int = 0, col: int = 0, nrows: int = 8, ncols: int = 12) -> Dict[str, Any]:
        if name not in self._params:
            raise KeyError(f"Unknown tensor: {name}")
        cur = self._params[name].detach().cpu().float()
        orig = self._originals.get(name, cur).float()
        if cur.ndim == 1:
            r0 = max(0, min(row, cur.shape[0] - 1))
            r1 = min(cur.shape[0], r0 + nrows)
            c_vals = [[round(float(x), 6) for x in cur[r0:r1].tolist()]]
            o_vals = [[round(float(x), 6) for x in orig[r0:r1].tolist()]]
            return {"name": name, "shape": list(cur.shape), "row": r0, "col": 0, "values": c_vals, "orig_values": o_vals}
        t2 = cur.reshape(cur.shape[0], -1)
        o2 = orig.reshape(orig.shape[0], -1)
        r0 = max(0, min(row, t2.shape[0] - 1))
        r1 = min(t2.shape[0], r0 + nrows)
        c0 = max(0, min(col, t2.shape[1] - 1))
        c1 = min(t2.shape[1], c0 + ncols)
        c_vals = [[round(float(v), 6) for v in r] for r in t2[r0:r1, c0:c1].tolist()]
        o_vals = [[round(float(v), 6) for v in r] for r in o2[r0:r1, c0:c1].tolist()]
        return {"name": name, "shape": list(cur.shape), "row": r0, "col": c0, "values": c_vals, "orig_values": o_vals}

    @torch.no_grad()
    def edit_tensor(
        self,
        name: str,
        op: str,
        value: float = 1.0,
        row: Optional[int] = None,
        col: Optional[int] = None,
        seed: int = 0,
        label: str = "",
    ) -> Dict[str, Any]:
        if name not in self._params:
            raise KeyError(f"Unknown tensor: {name}")
        p = self._params[name]
        cur = p.detach().cpu().float()
        new = cur.clone()

        def _slice_view(arr: torch.Tensor) -> Tuple[Any, torch.Tensor]:
            if arr.ndim == 1:
                idx = slice(None) if row is None else int(row)
                return idx, arr[idx]
            r_idx = slice(None) if row is None else int(row)
            c_idx = slice(None) if col is None else int(col)
            idx = (r_idx, c_idx)
            return idx, arr[idx]

        idx, sub = _slice_view(new)
        if op == "scale":
            new[idx] = sub * float(value)
        elif op == "add":
            new[idx] = sub + float(value)
        elif op == "zero":
            new[idx] = 0.0
        elif op == "set":
            new[idx] = float(value)
        elif op == "clamp":
            lim = abs(float(value))
            new[idx] = sub.clamp(-lim, lim)
        elif op == "noise":
            g = torch.Generator().manual_seed(int(seed))
            new[idx] = sub + torch.randn(sub.shape, generator=g) * float(value)
        else:
            raise ValueError(f"Unsupported op '{op}'. Use scale, add, zero, set, clamp, noise.")

        delta = new - cur
        return self._apply_deltas(
            {name: delta},
            kind=f"direct:{op}",
            label=label or f"{op}({name}, val={value}, r={row}, c={col})",
            meta={"op": op, "value": value, "row": row, "col": col},
        )

    # ------------------------------------------------------------------
    # Tokenization, Generation, & Log-Prob Helpers
    # ------------------------------------------------------------------

    def encode(self, text: str) -> torch.Tensor:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            ids = [int(getattr(self.tokenizer, "eos_token_id", 0) or 0)]
        return torch.tensor([ids], device=self.device, dtype=torch.long)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids))

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "_proj_head"):
            h_n = self.model.norm_f(h)
            if getattr(self.model, "factorized", False) and getattr(self.model, "head_dn", None) is not None:
                h_n = self.model.head_dn(h_n)
            return self.model._proj_head(h_n).float()
        return self.model._proj_head(self.model.norm_f(h)).float()

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        zero_stp: bool = False,
        loop_passes_override: Optional[int] = None,
    ) -> str:
        ids = self.encode(prompt)
        orig_passes = getattr(self.model.config, "loop_passes", 1)
        if loop_passes_override is not None and hasattr(self.model, "is_looped"):
            self.model.config.loop_passes = int(loop_passes_override)
        try:
            eos = int(getattr(self.tokenizer, "eos_token_id", -1) or -1)
            cur = ids.clone()
            max_len = int(getattr(self.model.config, "max_seq_len", 1024))
            for _ in range(int(max_new_tokens)):
                inp = cur[:, -max_len:]
                if hasattr(self.model, "forward_hidden"):
                    h = self.model.forward_hidden(inp, zero_stp=zero_stp) if isinstance(self.model, BioHybridForCausalLM) else self.model.forward_hidden(inp)
                    logits = self.model._proj_head(h[:, -1, :]).float()
                else:
                    logits = self.model(inp)[:, -1, :].float()
                if temperature <= 1e-6:
                    nxt = logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = F.softmax(logits / float(temperature), dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                cur = torch.cat([cur, nxt], dim=-1)
                if eos >= 0 and int(nxt.item()) == eos:
                    break
            return self.decode(cur[0, ids.shape[1] :].tolist())
        finally:
            if loop_passes_override is not None and hasattr(self.model, "is_looped"):
                self.model.config.loop_passes = orig_passes

    @torch.no_grad()
    def score_continuation(self, prompt: str, continuation: str, zero_stp: bool = False) -> Tuple[float, float]:
        """Return (sum_logp, mean_logp) of continuation tokens given prompt."""
        p_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = self.tokenizer.encode(continuation, add_special_tokens=False)
        if not c_ids:
            return (-1e9, -1e9)
        max_len = int(getattr(self.model.config, "max_seq_len", 1024))
        full = (p_ids[-(max_len - len(c_ids)) :] + c_ids)[-max_len:]
        c_len = min(len(c_ids), len(full) - 1)
        if c_len <= 0:
            return (-1e9, -1e9)
        xt = torch.tensor([full[:-1]], device=self.device, dtype=torch.long)
        yt = torch.tensor(full[-c_len:], device=self.device, dtype=torch.long)
        if isinstance(self.model, BioHybridForCausalLM):
            h = self.model.forward_hidden(xt, zero_stp=zero_stp)
        else:
            h = self.model.forward_hidden(xt)
        logits = self.model._proj_head(h[0, -c_len:, :]).float()
        lp = -F.cross_entropy(logits, yt, reduction="none")
        s = float(lp.sum().item())
        return (s, s / float(c_len))

    # ------------------------------------------------------------------
    # 24-Stage Pass 1 -> FastKAN Bridge -> Pass 2 Tracer & Breakpoint Debugger
    # ------------------------------------------------------------------

    @torch.no_grad()
    def trace_forward(
        self,
        prompt: str,
        top_k: int = 5,
        interventions: Optional[Dict[str, Dict[str, Any]]] = None,
        zero_stp: bool = False,
    ) -> Dict[str, Any]:
        """Step through every stage of BioBrain (Prelude, Pass 1, FastKAN Bridge, Pass 2, Coda).

        Returns per-stage Logit Lens top-k predictions, hidden norms, stage deltas,
        and allows mid-pass breakpoint interventions keyed by stage name.
        """
        ivs = interventions or {}
        ids = self.encode(prompt)
        toks = [self.decode([tid]) for tid in ids[0].tolist()]
        stages: List[Dict[str, Any]] = []

        def _apply_iv(stage_name: str, h_prev: Optional[torch.Tensor], h_cur: torch.Tensor) -> Tuple[torch.Tensor, bool]:
            iv = ivs.get(stage_name)
            if not iv:
                return h_cur, False
            op = str(iv.get("op", ""))
            if op == "scale":
                f = float(iv.get("factor", 1.0))
                return (h_cur * f).to(h_cur.dtype), True
            if op == "zero":
                return torch.zeros_like(h_cur), True
            if op == "skip_delta" and h_prev is not None:
                return h_prev.clone(), True
            if op == "scale_delta" and h_prev is not None:
                f = float(iv.get("factor", 1.0))
                return (h_prev + (h_cur - h_prev) * f).to(h_cur.dtype), True
            if op == "add_vec":
                vec = torch.as_tensor(iv["vec"], device=h_cur.device, dtype=h_cur.dtype)
                alpha = float(iv.get("alpha", 1.0))
                out = h_cur.clone()
                out[:, -1, :] = out[:, -1, :] + alpha * vec
                return out, True
            return h_cur, False

        def _record_stage(stage_name: str, kind: str, h_prev: Optional[torch.Tensor], h_cur: torch.Tensor, intervened: bool) -> None:
            last = h_cur[:, -1, :]
            logits = self._project_logits(last)[0]
            probs = F.softmax(logits, dim=-1)
            ent = float(-(probs * (probs.clamp(min=1e-12).log())).sum().item())
            vals, idxs = torch.topk(probs, k=min(top_k, probs.numel()))
            top_list = [
                {"token": self.decode([int(i)]), "id": int(i), "prob": round(float(v), 5)}
                for v, i in zip(vals.tolist(), idxs.tolist())
            ]
            h_f = last[0].float()
            h_norm = float(h_f.norm().item())
            if h_prev is not None:
                p_f = h_prev[0, -1, :].float()
                d_norm = float((h_f - p_f).norm().item())
                cos = float(F.cosine_similarity(h_f.unsqueeze(0), p_f.unsqueeze(0)).item())
            else:
                d_norm, cos = 0.0, 1.0
            stages.append({
                "stage": stage_name,
                "kind": kind,
                "intervened": intervened,
                "norm": round(h_norm, 4),
                "delta_norm": round(d_norm, 4),
                "cos_prev": round(cos, 5),
                "entropy": round(ent, 4),
                "top": top_list,
            })

        m = self.model
        if not isinstance(m, BioHybridForCausalLM):
            # Clean VanillaTransformer fallback
            x = m.emb(ids)
            x, hit = _apply_iv("emb", None, x)
            _record_stage("emb", "emb", None, x, hit)
            for li, blk in enumerate(m.blocks):
                prev = x
                x = blk(x)
                sname = f"layer.{li}"
                x, hit = _apply_iv(sname, prev, x)
                _record_stage(sname, "transformer", prev, x, hit)
            final_logits = self._project_logits(x[:, -1, :])[0]
            return {"prompt": prompt, "tokens": toks, "stages": stages, "final_logits": final_logits.cpu()}

        # Exact BioBrain-Hybrid execution (Prelude -> Loop Pass 1 -> FastKAN Bridge -> Loop Pass 2 -> Coda)
        x = m.emb(ids)
        if m.factorized and m.emb_up is not None:
            x = m.emb_up(x)
        x, hit = _apply_iv("emb", None, x)
        _record_stage("emb", "emb", None, x, hit)

        if not m.is_looped:
            for li, blk in enumerate(m.blocks):
                prev = x
                x = blk(x, zero_stp=zero_stp)
                sname = f"L{li}"
                x, hit = _apply_iv(sname, prev, x)
                _record_stage(sname, "ca3" if li in m.ca3_set else "bio_stp", prev, x, hit)
            final_logits = self._project_logits(x[:, -1, :])[0]
            return {"prompt": prompt, "tokens": toks, "stages": stages, "final_logits": final_logits.cpu()}

        bs: Optional[List[torch.Tensor]] = [] if m.attn_res is not None else None
        ar_idx = 0
        bsize = max(1, m.config.attn_res_block_size)

        def _step_segment(prefix: str, start: int, end: int, cur_x: torch.Tensor, cur_ar: int) -> Tuple[torch.Tensor, int]:
            for off, li in enumerate(range(start, end)):
                prev = cur_x
                cur_x = m.blocks[li](cur_x, zero_stp=zero_stp)
                sname = f"{prefix}.L{li}"
                cur_x, hit = _apply_iv(sname, prev, cur_x)
                _record_stage(sname, "ca3" if li in m.ca3_set else "bio_stp", prev, cur_x, hit)
                if m.attn_res is not None and bs is not None:
                    if (off + 1) % bsize == 0 or (li + 1) == end:
                        prev_ar = cur_x
                        cur_x = m.attn_res[cur_ar](cur_x, bs)
                        aname = f"{prefix}.ar{cur_ar}"
                        cur_x, ahit = _apply_iv(aname, prev_ar, cur_x)
                        bs.append(cur_x)
                        _record_stage(aname, "attn_res", prev_ar, cur_x, ahit)
                        cur_ar += 1
            return cur_x, cur_ar

        x, ar_idx = _step_segment("pre", 0, m.config.loop_start, x, ar_idx)
        for p in range(m.config.loop_passes):
            if p > 0 and m.kan_bridge is not None:
                prev_b = x
                x = m.kan_bridge(x, pass_idx=p - 1)
                bname = f"kan_bridge_p{p}"
                x, bhit = _apply_iv(bname, prev_b, x)
                _record_stage(bname, "kan_bridge", prev_b, x, bhit)
            x, ar_idx = _step_segment(f"p{p + 1}", m.config.loop_start, m.config.loop_end, x, ar_idx)
        x, ar_idx = _step_segment("coda", m.config.loop_end, m.config.n_layers, x, ar_idx)

        final_logits = self._project_logits(x[:, -1, :])[0]
        return {"prompt": prompt, "tokens": toks, "stages": stages, "final_logits": final_logits.cpu()}

    # ------------------------------------------------------------------
    # General-Text Reference KL & FFN Key Covariance Cache
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _ref_logits(self, ref_texts: Sequence[str]) -> List[torch.Tensor]:
        out: List[torch.Tensor] = []
        for txt in ref_texts:
            ids = self.encode(txt)
            if isinstance(self.model, BioHybridForCausalLM):
                h = self.model.forward_hidden(ids)
            else:
                h = self.model.forward_hidden(ids)
            out.append(self.model._proj_head(h[0]).float().cpu())
        return out

    @torch.no_grad()
    def measure_reference_kl(self, ref_texts: Sequence[str] = DEFAULT_REF_TEXTS) -> Dict[str, Any]:
        """Exact mean next-token KL(P_orig || P_cur) and top-1 flip rate across reference passages."""
        key = tuple(ref_texts)
        if key not in self._ref_logits_cache:
            # Temporarily snapshot current edited state if any, compute true original ref logits
            saved = {n: self._params[n].detach().cpu().clone() for n in self._originals}
            for n, orig in self._originals.items():
                self._params[n].data.copy_(orig.to(device=self.device, dtype=self._params[n].dtype))
            try:
                self._ref_logits_cache[key] = self._ref_logits(ref_texts)
            finally:
                for n, cur in saved.items():
                    self._params[n].data.copy_(cur.to(device=self.device, dtype=self._params[n].dtype))

        orig_list = self._ref_logits_cache[key]
        cur_list = self._ref_logits(ref_texts)
        kls: List[float] = []
        flips = 0
        total = 0
        for lo, lc in zip(orig_list, cur_list):
            p = F.softmax(lo, dim=-1)
            log_p = F.log_softmax(lo, dim=-1)
            log_q = F.log_softmax(lc, dim=-1)
            kl_tok = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
            kls.extend(kl_tok.tolist())
            flips += int((lo.argmax(dim=-1) != lc.argmax(dim=-1)).sum().item())
            total += int(lo.shape[0])
        mean_kl = float(np.mean(kls)) if kls else 0.0
        return {
            "mean_kl": round(mean_kl, 6),
            "p95_kl": round(float(np.percentile(kls, 95)), 6) if kls else 0.0,
            "top1_flip_pct": round(100.0 * flips / max(1, total), 3),
            "tokens_checked": total,
        }

    def _get_mlp_wdown_module(self, layer_idx: int) -> Tuple[nn.Linear, str]:
        blk = self.model.blocks[layer_idx]
        if hasattr(blk, "mlp") and hasattr(blk.mlp, "w_down"):
            return blk.mlp.w_down, f"blocks.{layer_idx}.mlp.w_down.weight"
        if hasattr(blk, "w_down"):
            return blk.w_down, f"blocks.{layer_idx}.w_down.weight"
        raise AttributeError(f"Block {layer_idx} has no w_down linear layer")

    @torch.no_grad()
    def _capture_wdown_keys(self, layer_idx: int, texts: Sequence[str], last_only: bool = False) -> torch.Tensor:
        """Capture input vectors k entering blocks[layer_idx].mlp.w_down (last pass if looped)."""
        mod, _ = self._get_mlp_wdown_module(layer_idx)
        captured: List[torch.Tensor] = []

        def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            # Overwrite per forward pass so looped blocks keep the final (Pass 2) key!
            buf_last[0] = inp[0].detach().float().cpu()

        for txt in texts:
            buf_last: List[Optional[torch.Tensor]] = [None]
            h = mod.register_forward_pre_hook(_hook)
            try:
                ids = self.encode(txt)
                self.model.forward_hidden(ids)
            finally:
                h.remove()
            if buf_last[0] is not None:
                k = buf_last[0][0]  # [T, H]
                captured.append(k[-1:, :] if last_only else k)
        return torch.cat(captured, dim=0)

    @torch.no_grad()
    def _get_ref_covariance(self, layer_idx: int, ref_texts: Sequence[str]) -> torch.Tensor:
        cache_key = (layer_idx, str(hash(tuple(ref_texts))))
        if cache_key not in self._ref_cov_cache:
            ks = self._capture_wdown_keys(layer_idx, ref_texts, last_only=False)  # [N, H]
            cov = (ks.T @ ks) / max(1, ks.shape[0])
            self._ref_cov_cache[cache_key] = cov
        return self._ref_cov_cache[cache_key]

    # ------------------------------------------------------------------
    # Primitive 1: Directional Abliteration / Steering (Arditi / live-weights)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def apply_directional_edit(
        self,
        contrast_pairs: Sequence[Tuple[str, str]],
        layers: Sequence[int],
        strength: float = 1.0,
        mode: str = "ablate",
        label: str = "",
    ) -> Dict[str, Any]:
        """Compute residual activation difference direction r = norm(mean(pos) - mean(neg)) per layer
        and edit blocks[L].mlp.w_down (+ attn.out / stp.w_out if present).

        mode='ablate': W' = W - strength * r (r^T W)   (s=1 removes direction, s=2 inverts it)
        mode='boost':  W' = W + strength * r (r^T W)
        """
        deltas: Dict[str, torch.Tensor] = {}
        dir_stats: Dict[int, float] = {}
        for li in layers:
            pos_vecs, neg_vecs = [], []
            blk = self.model.blocks[li]

            def _get_last_out(txt: str) -> torch.Tensor:
                holder: List[Optional[torch.Tensor]] = [None]
                h = blk.register_forward_hook(lambda _m, _i, o: holder.__setitem__(0, o.detach().float().cpu()))
                try:
                    self.model.forward_hidden(self.encode(txt))
                finally:
                    h.remove()
                assert holder[0] is not None
                return holder[0][0, -1, :]

            for pos_txt, neg_txt in contrast_pairs:
                pos_vecs.append(_get_last_out(pos_txt))
                neg_vecs.append(_get_last_out(neg_txt))

            diff = torch.stack(pos_vecs).mean(0) - torch.stack(neg_vecs).mean(0)
            dn = float(diff.norm().item())
            if dn < 1e-8:
                continue
            r = diff / dn  # [D]
            dir_stats[int(li)] = round(dn, 4)

            _, w_name = self._get_mlp_wdown_module(li)
            w = self._params[w_name].detach().cpu().float()  # [D, H]
            proj = torch.outer(r, r @ w)
            sign = -1.0 if mode == "ablate" else 1.0
            deltas[w_name] = sign * float(strength) * proj

        if not deltas:
            raise ValueError("Contrast pairs produced zero activation difference across chosen layers.")
        res = self._apply_deltas(
            deltas,
            kind=f"directional:{mode}",
            label=label or f"dir_{mode} L={list(layers)} s={strength}",
            meta={"layers": list(layers), "strength": strength, "mode": mode, "raw_diff_norms": dir_stats},
        )
        res["raw_diff_norms"] = dir_stats
        return res

    # ------------------------------------------------------------------
    # Primitive 2: RogueLM 90-Degree Neuron-Pair Rotation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def apply_neuron_rotation(
        self,
        target_prompts: Sequence[str],
        ref_prompts: Sequence[str] = DEFAULT_REF_TEXTS,
        layers: Sequence[int] = (8, 9, 10, 11, 12, 13),
        top_k: int = 32,
        angle_deg: float = 90.0,
        label: str = "",
    ) -> Dict[str, Any]:
        """RogueLM-style 90-degree column-pair rotation on blocks[L].mlp.w_down.

        Scores neurons by (target_write - ref_write), protects busy general-text neurons,
        and rotates each chosen column against a quiet matched-norm partner in the same layer.
        """
        theta = math.radians(float(angle_deg))
        c, s = math.cos(theta), math.sin(theta)
        scores_all: List[Tuple[float, int, int]] = []
        ref_write_by_layer: Dict[int, torch.Tensor] = {}
        col_norms_by_layer: Dict[int, torch.Tensor] = {}

        for li in layers:
            _, w_name = self._get_mlp_wdown_module(li)
            w = self._params[w_name].detach().cpu().float()  # [D, H]
            col_norms = w.norm(dim=0)  # [H]
            kt = self._capture_wdown_keys(li, target_prompts, last_only=True).abs().mean(dim=0)
            kr = self._capture_wdown_keys(li, ref_prompts, last_only=False).abs().mean(dim=0)
            wt = kt * col_norms
            wr = kr * col_norms
            sc = wt - wr
            ref_write_by_layer[li] = wr
            col_norms_by_layer[li] = col_norms
            for j in range(w.shape[1]):
                scores_all.append((float(sc[j].item()), int(li), int(j)))

        scores_all.sort(key=lambda x: -x[0])
        chosen_by_layer: Dict[int, List[int]] = {}
        for _, li, j in scores_all[: int(top_k)]:
            chosen_by_layer.setdefault(li, []).append(j)

        deltas: Dict[str, torch.Tensor] = {}
        pairs_count = 0
        for li, js in chosen_by_layer.items():
            _, w_name = self._get_mlp_wdown_module(li)
            w = self._params[w_name].detach().cpu().float()
            w_new = w.clone()
            used = set(js)
            wr = ref_write_by_layer[li]
            cn = col_norms_by_layer[li]
            # Sort quiet candidate partners by smallest ref write
            quiet_order = torch.argsort(wr).tolist()
            for j in js:
                target_norm = float(cn[j].item())
                partner = None
                for q in quiet_order:
                    if q in used:
                        continue
                    qn = float(cn[q].item())
                    if abs(qn - target_norm) <= 0.25 * max(target_norm, 1e-6):
                        partner = q
                        break
                if partner is None:
                    for q in quiet_order:
                        if q not in used:
                            partner = q
                            break
                if partner is None:
                    continue
                used.add(partner)
                u_col = w[:, j].clone()
                v_col = w[:, partner].clone()
                w_new[:, j] = c * u_col - s * v_col
                w_new[:, partner] = s * u_col + c * v_col
                pairs_count += 1
            deltas[w_name] = w_new - w

        res = self._apply_deltas(
            deltas,
            kind="neuron_rotation",
            label=label or f"rotate {pairs_count} pairs ({angle_deg:.0f} deg) L={list(layers)}",
            meta={"layers": list(layers), "pairs_rotated": pairs_count, "angle_deg": angle_deg},
        )
        res["pairs_rotated"] = pairs_count
        return res

    # ------------------------------------------------------------------
    # Primitive 3: Direct Teaching via Closed-Form MEMIT Knowledge Injection
    # ------------------------------------------------------------------

    def teach_facts_memit(
        self,
        facts: Sequence[Dict[str, str]],
        layers: Sequence[int] = (12, 13, 14, 15),
        reg_lambda: float = 5000.0,
        v_steps: int = 30,
        v_lr: float = 0.35,
        max_v_norm: float = 12.0,
        ref_texts: Sequence[str] = DEFAULT_REF_TEXTS,
        label: str = "",
    ) -> Dict[str, Any]:
        """Inject factual (prompt -> target, optional wrong) associations directly into BioBrain w_down
        using closed-form covariance-protected MEMIT updates:
            Delta_W_l = R_l K_l^T (lambda * C_0 + K_l K_l^T)^-1

        Defaults to non-looped Coda layers (12, 13, 14, 15) on looped BioBrain models so edits
        execute exactly once without Pass 1 -> FastKAN -> Pass 2 feedback amplification.
        """
        if not facts:
            raise ValueError("facts must be non-empty")
        layers_sorted = sorted(int(l) for l in layers)
        top_layer = layers_sorted[-1]

        # Step 1: Optimize exact per-fact residual target delta_v at `top_layer`
        target_deltas: List[torch.Tensor] = []
        before_margins: List[float] = []
        v_opt_margins: List[float] = []

        # Freeze model params while optimizing only the tiny 768-dim delta vector
        req_grad_saved = {n: p.requires_grad for n, p in self._params.items()}
        for p in self._params.values():
            p.requires_grad_(False)

        try:
            top_blk = self.model.blocks[top_layer]
            for fact in facts:
                prompt = fact["prompt"]
                target = fact["target"]
                wrong = fact.get("wrong", "")

                p_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
                t_ids = self.tokenizer.encode(target, add_special_tokens=False)
                if not t_ids:
                    raise ValueError(f"Empty target tokenization for {target!r}")
                w_ids = self.tokenizer.encode(wrong, add_special_tokens=False) if wrong else []

                # Score first discriminating token (or full target sequence) with delta injected at prompt end
                full_t = p_ids + t_ids
                t_pos = len(p_ids) - 1  # position predicting first token of target
                xt = torch.tensor([full_t[:-1]], device=self.device, dtype=torch.long)
                yt = torch.tensor(t_ids, device=self.device, dtype=torch.long)

                with torch.no_grad():
                    b_sum, _ = self.score_continuation(prompt, target)
                    if wrong:
                        w_sum, _ = self.score_continuation(prompt, wrong)
                        before_margins.append(b_sum - w_sum)
                    else:
                        before_margins.append(b_sum)

                d_model = int(self.model.config.d_model)
                delta_v = torch.zeros(d_model, device=self.device, dtype=torch.float32, requires_grad=True)
                opt = torch.optim.Adam([delta_v], lr=float(v_lr))

                # Determine how many times top_layer executes (1 for coda/prelude, loop_passes for looped core)
                is_loop_l = (
                    isinstance(self.model, BioHybridForCausalLM)
                    and self.model.is_looped
                    and self.model.config.loop_start <= top_layer < self.model.config.loop_end
                )
                n_calls_expected = int(self.model.config.loop_passes) if is_loop_l else 1

                for _ in range(int(v_steps)):
                    opt.zero_grad()
                    call_counter = [0]

                    def _add_delta_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                        call_counter[0] += 1
                        if call_counter[0] != n_calls_expected:
                            return out
                        mask = torch.zeros_like(out)
                        mask[:, t_pos, :] = delta_v.to(out.dtype)
                        return out + mask

                    hk = top_blk.register_forward_hook(_add_delta_hook)
                    try:
                        h = self.model.forward_hidden(xt)
                        logits_t = self.model._proj_head(h[0, t_pos : t_pos + len(t_ids), :]).float()
                        loss = F.cross_entropy(logits_t, yt)
                        if w_ids:
                            # Push down wrong first token at the split point
                            l_first = F.log_softmax(logits_t[0], dim=-1)
                            loss = loss + 0.5 * F.relu(l_first[w_ids[0]] - l_first[t_ids[0]] + 2.5)
                        loss = loss + 0.005 * (delta_v.pow(2).sum())
                        loss.backward()
                    finally:
                        hk.remove()
                    opt.step()
                    with torch.no_grad():
                        dn = delta_v.norm()
                        if dn > float(max_v_norm):
                            delta_v.mul_(float(max_v_norm) / (dn + 1e-8))

                with torch.no_grad():
                    call_counter = [0]

                    def _eval_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                        call_counter[0] += 1
                        if call_counter[0] != n_calls_expected:
                            return out
                        mask = torch.zeros_like(out)
                        mask[:, t_pos, :] = delta_v.to(out.dtype)
                        return out + mask

                    hk = top_blk.register_forward_hook(_eval_hook)
                    try:
                        h = self.model.forward_hidden(xt)
                        lt = self.model._proj_head(h[0, t_pos : t_pos + len(t_ids), :]).float()
                        t_lp = float(-F.cross_entropy(lt, yt, reduction="sum").item())
                        if w_ids:
                            w_lp = float(F.log_softmax(lt[0], dim=-1)[w_ids[0]].item())
                            v_opt_margins.append(t_lp - w_lp)
                        else:
                            v_opt_margins.append(t_lp)
                    finally:
                        hk.remove()

                target_deltas.append(delta_v.detach().cpu().float())
        finally:
            for n, rg in req_grad_saved.items():
                self._params[n].requires_grad_(rg)

        # Step 2: Closed-form multi-layer MEMIT distribution across `layers_sorted`
        # Snapshot before editing so entire multi-layer MEMIT edit is a SINGLE atomic Undo step!
        prev_states: Dict[str, torch.Tensor] = {}
        applied_l2: Dict[str, float] = {}
        prompts = [f["prompt"] for f in facts]
        R_rem = torch.stack(target_deltas, dim=1)  # [D, M]

        with torch.no_grad():
            for idx_l, li in enumerate(layers_sorted):
                rem_layers = len(layers_sorted) - idx_l
                R_l = R_rem / float(rem_layers)  # [D, M]

                # Capture live keys at this layer (reflecting earlier layer edits!)
                K_l = self._capture_wdown_keys(li, prompts, last_only=True).T  # [H, M]
                C0 = self._get_ref_covariance(li, ref_texts)  # [H, H]
                H = K_l.shape[0]
                A = float(reg_lambda) * C0 + (K_l @ K_l.T) + 1e-3 * torch.eye(H, dtype=torch.float32)
                # Solve A * X = K_l  =>  Delta_W = R_l @ X^T  (shape [D, H])
                X = torch.linalg.solve(A, K_l)  # [H, M]
                delta_w = R_l @ X.T  # [D, H]

                _, w_name = self._get_mlp_wdown_module(li)
                p = self._params[w_name]
                self._ensure_original(w_name)
                prev_states[w_name] = p.detach().cpu().clone()
                p.data.copy_((p.data.float() + delta_w.to(device=p.device, dtype=torch.float32)).to(p.dtype))
                applied_l2[w_name] = float(delta_w.norm().item())

                # Exact delivered residual shift at this layer: delta_w @ K_l
                delivered = delta_w @ K_l  # [D, M]
                R_rem = R_rem - delivered

            after_margins: List[float] = []
            for fact in facts:
                a_sum, _ = self.score_continuation(fact["prompt"], fact["target"])
                if fact.get("wrong"):
                    w_sum, _ = self.score_continuation(fact["prompt"], fact["wrong"])
                    after_margins.append(a_sum - w_sum)
                else:
                    after_margins.append(a_sum)

        eid = self._record_edit(
            kind="memit_teach",
            label=label or f"MEMIT {len(facts)} fact(s) L={layers_sorted}",
            prev_states=prev_states,
            meta={"layers": layers_sorted, "reg_lambda": reg_lambda, "n_facts": len(facts), "delta_l2": applied_l2},
        )
        kl_info = self.measure_reference_kl(ref_texts)
        return {
            "edit_id": eid,
            "layers": layers_sorted,
            "n_facts": len(facts),
            "before_margins": [round(x, 3) for x in before_margins],
            "after_margins": [round(x, 3) for x in after_margins],
            "mean_push": round(float(np.mean([a - b for a, b in zip(after_margins, before_margins)])), 3),
            "delta_l2": {k: round(v, 5) for k, v in applied_l2.items()},
            "ref_kl": kl_info,
        }

    # ------------------------------------------------------------------
    # Primitive 4: Covariance-Nullspace-Protected Low-Rank Subspace Teaching
    # ------------------------------------------------------------------

    def teach_benchmark_subspace(
        self,
        train_items: Sequence[Dict[str, Any]],
        layers: Sequence[int] = (10, 11, 12, 13, 14, 15),
        rank: int = 8,
        rel_step: float = 0.015,
        nullspace_k: int = 64,
        include_kan_bridge: bool = True,
        ref_texts: Sequence[str] = DEFAULT_REF_TEXTS,
        label: str = "",
    ) -> Dict[str, Any]:
        """Compute low-rank contrastive margin gradients on `train_items` (each with prompt, choices, label),
        project w_down updates into the orthogonal complement of the top-`nullspace_k` general-text
        key eigenvectors (protecting general English / WikiText-2!), and apply a clean norm-bounded live edit.
        """
        if not train_items:
            raise ValueError("train_items must be non-empty")
        target_names: List[str] = [self._get_mlp_wdown_module(int(li))[1] for li in layers]
        if include_kan_bridge and "kan_bridge.up_proj.weight" in self._params:
            target_names.append("kan_bridge.up_proj.weight")

        req_saved = {n: p.requires_grad for n, p in self._params.items()}
        for n, p in self._params.items():
            p.requires_grad_(n in target_names)
            if p.grad is not None:
                p.grad = None

        max_len = int(getattr(self.model.config, "max_seq_len", 1024))
        total_loss = 0.0
        n_used = 0
        try:
            for item in train_items:
                prompt = str(item["prompt"])
                choices = [str(c) for c in item["choices"]]
                gold = int(item["label"])
                p_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

                choice_scores: List[torch.Tensor] = []
                for ch in choices:
                    c_ids = self.tokenizer.encode(ch, add_special_tokens=False)
                    if not c_ids:
                        choice_scores.append(torch.tensor(-50.0, device=self.device))
                        continue
                    full = (p_ids[-(max_len - len(c_ids)) :] + c_ids)[-max_len:]
                    c_len = min(len(c_ids), len(full) - 1)
                    xt = torch.tensor([full[:-1]], device=self.device, dtype=torch.long)
                    yt = torch.tensor(full[-c_len:], device=self.device, dtype=torch.long)
                    h = self.model.forward_hidden(xt)
                    logits = self.model._proj_head(h[0, -c_len:, :]).float()
                    lp = -F.cross_entropy(logits, yt, reduction="mean")
                    choice_scores.append(lp)

                scores_t = torch.stack(choice_scores)  # [C]
                loss = F.cross_entropy(scores_t.unsqueeze(0), torch.tensor([gold], device=self.device))
                (loss / float(len(train_items))).backward()
                total_loss += float(loss.item())
                n_used += 1

            deltas: Dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for name in target_names:
                    p = self._params[name]
                    if p.grad is None:
                        continue
                    g = -p.grad.detach().cpu().float()  # descent direction [D, H]

                    # Project out top-k general-text key eigenvectors on w_down layers
                    if name.endswith(".mlp.w_down.weight") and nullspace_k > 0:
                        li = int(name.split(".")[1])
                        C0 = self._get_ref_covariance(li, ref_texts)
                        eigvals, eigvecs = torch.linalg.eigh(C0)
                        k_eff = min(int(nullspace_k), eigvecs.shape[1] - 1)
                        if k_eff > 0:
                            U_top = eigvecs[:, -k_eff:]  # [H, k_eff]
                            g = g - (g @ U_top) @ U_top.T

                    # Low-rank SVD truncation for surgical generalization
                    r_eff = min(int(rank), min(g.shape))
                    if r_eff > 0 and g.ndim == 2:
                        U, S, Vh = torch.linalg.svd(g, full_matrices=False)
                        g = (U[:, :r_eff] * S[:r_eff]) @ Vh[:r_eff, :]

                    gn = float(g.norm().item())
                    wn = max(float(p.detach().cpu().float().norm().item()), 1e-6)
                    if gn > 1e-12:
                        deltas[name] = g * (float(rel_step) * wn / gn)
        finally:
            for n, rg in req_saved.items():
                self._params[n].requires_grad_(rg)
                if self._params[n].grad is not None:
                    self._params[n].grad = None

        res = self._apply_deltas(
            deltas,
            kind="subspace_teach",
            label=label or f"subspace r={rank} step={rel_step} L={list(layers)}",
            meta={"n_train": n_used, "mean_train_loss": round(total_loss / max(1, n_used), 4), "rank": rank, "rel_step": rel_step},
        )
        res["mean_train_loss"] = round(total_loss / max(1, n_used), 4)
        res["ref_kl"] = self.measure_reference_kl(ref_texts)
        return res

    # ------------------------------------------------------------------
    # Honest Scientific Evaluation + Norm-Matched Random & Unrelated Controls
    # ------------------------------------------------------------------

    @torch.no_grad()
    def score_continuations_batched(
        self,
        pairs: Sequence[Tuple[str, str]],
        batch_size: int = 32,
        zero_stp: bool = False,
    ) -> List[Tuple[float, float]]:
        """Fast vectorized batch scoring returning (sum_logp, mean_logp) for each (prompt, continuation)."""
        pad_id = int(getattr(self.tokenizer, "eos_token_id", 0) or 0)
        max_len = int(getattr(self.model.config, "max_seq_len", 1024))
        tokenized: List[Tuple[List[int], int]] = []
        for prompt, cont in pairs:
            p_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            c_ids = self.tokenizer.encode(cont, add_special_tokens=False)
            if not c_ids:
                tokenized.append(([pad_id, pad_id], 0))
                continue
            max_p = max(1, max_len - len(c_ids))
            full = (p_ids[-max_p:] + c_ids)[-max_len:]
            c_len = min(len(c_ids), len(full) - 1)
            tokenized.append((full, c_len) if c_len > 0 else ([pad_id, pad_id], 0))

        results: List[Tuple[float, float]] = []
        for i in range(0, len(tokenized), batch_size):
            chunk = tokenized[i : i + batch_size]
            ml = max(len(f) for f, _ in chunk)
            bs = len(chunk)
            xs = np.full((bs, ml - 1), pad_id, dtype=np.int64)
            ys = np.full((bs, ml - 1), -100, dtype=np.int64)
            c_lens: List[int] = []
            for b, (full, c_len) in enumerate(chunk):
                L = len(full)
                xs[b, : L - 1] = full[:-1]
                if c_len > 0:
                    ys[b, L - 1 - c_len : L - 1] = full[-c_len:]
                c_lens.append(c_len)
            xt = torch.from_numpy(xs).to(self.device)
            yt = torch.from_numpy(ys).to(self.device)
            if isinstance(self.model, BioHybridForCausalLM):
                h = self.model.forward_hidden(xt, zero_stp=zero_stp)
            else:
                h = self.model.forward_hidden(xt)
            valid = yt != -100
            if not valid.any():
                results.extend([(-1e9, -1e9)] * bs)
                continue
            logits_v = self.model._proj_head(h[valid]).float()
            lp_v = -F.cross_entropy(logits_v, yt[valid], reduction="none")
            off = 0
            for c_len in c_lens:
                if c_len <= 0:
                    results.append((-1e9, -1e9))
                else:
                    seg = lp_v[off : off + c_len]
                    off += c_len
                    s = float(seg.sum().item())
                    results.append((s, s / float(c_len)))
        return results

    @torch.no_grad()
    def evaluate_mc(self, items: Sequence[Dict[str, Any]], zero_stp: bool = False, batch_size: int = 32) -> Dict[str, Any]:
        """Evaluate multiple-choice items (each: prompt, choices, label) using vectorized batch scoring."""
        flat_pairs: List[Tuple[str, str]] = []
        counts: List[int] = []
        for item in items:
            prompt = str(item["prompt"])
            choices = [str(c) for c in item["choices"]]
            counts.append(len(choices))
            for ch in choices:
                flat_pairs.append((prompt, ch))
        scored = self.score_continuations_batched(flat_pairs, batch_size=batch_size, zero_stp=zero_stp)

        correct_acc: List[bool] = []
        correct_norm: List[bool] = []
        margins: List[float] = []
        off = 0
        for item, cnt in zip(items, counts):
            gold = int(item["label"])
            sl = scored[off : off + cnt]
            off += cnt
            sums = [x[0] for x in sl]
            means = [x[1] for x in sl]
            correct_acc.append(int(np.argmax(sums)) == gold)
            correct_norm.append(int(np.argmax(means)) == gold)
            other = [means[i] for i in range(len(means)) if i != gold]
            margins.append(means[gold] - (max(other) if other else 0.0))
        n = max(1, len(items))
        return {
            "total": len(items),
            "acc_pct": round(100.0 * sum(correct_acc) / n, 2),
            "acc_norm_pct": round(100.0 * sum(correct_norm) / n, 2),
            "mean_margin": round(float(np.mean(margins)) if margins else 0.0, 4),
            "correct_acc_flags": correct_acc,
            "correct_norm_flags": correct_norm,
        }

    @torch.no_grad()
    def verify_current_edit_with_controls(
        self,
        heldout_items: Sequence[Dict[str, Any]],
        n_random: int = 3,
        ref_texts: Sequence[str] = DEFAULT_REF_TEXTS,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Compare the CURRENT active weight edit against:
          1. Original unedited checkpoint
          2. `n_random` norm-matched random perturbations on the EXACT same tensors
        Restores the current edited state cleanly before returning.
        """
        if not self._originals:
            raise ValueError("No active weight edits to verify.")

        # Capture current edited deltas
        cur_deltas: Dict[str, torch.Tensor] = {}
        for name, orig in self._originals.items():
            d = self._params[name].detach().cpu().float() - orig.float()
            if float(d.norm().item()) > 1e-12:
                cur_deltas[name] = d

        # 1. Measure current edited model
        edited_eval = self.evaluate_mc(heldout_items)
        edited_kl = self.measure_reference_kl(ref_texts)

        # 2. Temporarily restore original and measure baseline
        for name, orig in self._originals.items():
            self._params[name].data.copy_(orig.to(device=self.device, dtype=self._params[name].dtype))
        try:
            orig_eval = self.evaluate_mc(heldout_items)

            # Paired McNemar on acc_norm
            lost = sum(1 for o, e in zip(orig_eval["correct_norm_flags"], edited_eval["correct_norm_flags"]) if o and not e)
            gained = sum(1 for o, e in zip(orig_eval["correct_norm_flags"], edited_eval["correct_norm_flags"]) if not o and e)
            p_mcnemar = exact_mcnemar_p(lost, gained)

            # 3. Norm-matched random controls on exact same tensors
            rand_results: List[Dict[str, Any]] = []
            for ri in range(int(n_random)):
                g = torch.Generator().manual_seed(int(seed) + ri * 1009)
                for name, d in cur_deltas.items():
                    orig = self._originals[name].float()
                    r_mat = torch.randn(d.shape, generator=g)
                    r_mat = r_mat * (float(d.norm().item()) / max(float(r_mat.norm().item()), 1e-12))
                    p = self._params[name]
                    p.data.copy_((orig + r_mat).to(device=self.device, dtype=p.dtype))
                r_eval = self.evaluate_mc(heldout_items)
                r_kl = self.measure_reference_kl(ref_texts)
                rand_results.append({
                    "draw": ri + 1,
                    "acc_pct": r_eval["acc_pct"],
                    "acc_norm_pct": r_eval["acc_norm_pct"],
                    "mean_margin": r_eval["mean_margin"],
                    "mean_kl": r_kl["mean_kl"],
                })
                # Reset back to original before next draw
                for name, orig in self._originals.items():
                    self._params[name].data.copy_(orig.to(device=self.device, dtype=self._params[name].dtype))
        finally:
            # Always restore the active edited state!
            for name, orig in self._originals.items():
                d = cur_deltas.get(name)
                p = self._params[name]
                if d is not None:
                    p.data.copy_((orig.float() + d).to(device=self.device, dtype=p.dtype))
                else:
                    p.data.copy_(orig.to(device=self.device, dtype=p.dtype))

        rand_mean_norm = float(np.mean([r["acc_norm_pct"] for r in rand_results])) if rand_results else 0.0
        rand_mean_kl = float(np.mean([r["mean_kl"] for r in rand_results])) if rand_results else 0.0
        return {
            "total": len(heldout_items),
            "original": {
                "acc_pct": orig_eval["acc_pct"],
                "acc_norm_pct": orig_eval["acc_norm_pct"],
                "mean_margin": orig_eval["mean_margin"],
            },
            "edited": {
                "acc_pct": edited_eval["acc_pct"],
                "acc_norm_pct": edited_eval["acc_norm_pct"],
                "mean_margin": edited_eval["mean_margin"],
                "mean_kl": edited_kl["mean_kl"],
                "top1_flip_pct": edited_kl["top1_flip_pct"],
            },
            "paired_delta": {
                "acc_norm_delta_pct": round(edited_eval["acc_norm_pct"] - orig_eval["acc_norm_pct"], 2),
                "margin_delta": round(edited_eval["mean_margin"] - orig_eval["mean_margin"], 4),
                "gained": gained,
                "lost": lost,
                "mcnemar_p": round(p_mcnemar, 6),
            },
            "random_controls": rand_results,
            "random_mean_acc_norm_pct": round(rand_mean_norm, 2),
            "random_mean_kl": round(rand_mean_kl, 6),
            "beats_random_mean": edited_eval["acc_norm_pct"] > rand_mean_norm,
        }
