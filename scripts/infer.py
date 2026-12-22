#!/usr/bin/env python3
"""Run inference with BioBrain-Hybrid from a local checkpoint or HuggingFace repo."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from biobrain_hybrid import BioHybridConfig, BioHybridForCausalLM


def main() -> None:
    p = argparse.ArgumentParser(description="BioBrain-Hybrid text generation CLI")
    p.add_argument("--hf-repo", type=str, default="batteryphil/BioBrain-Hybrid-50M-1B")
    p.add_argument("--ckpt", type=str, default=None, help="Local model.pt path (overrides --hf-repo)")
    p.add_argument("--preset", type=str, default="50m")
    p.add_argument("--tokenizer", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--prompt", type=str, default="The discovery of deep-sea hydrothermal vents revealed that")
    p.add_argument("--max-new", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--rep-penalty", type=float, default=1.1)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--zero-stp", action="store_true", help="Causal lesion: silence all O(1) STP layers")
    args = p.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    if args.ckpt:
        ckpt_path = Path(args.ckpt)
        cfg = BioHybridConfig.from_preset(args.preset)
    else:
        from huggingface_hub import hf_hub_download

        ckpt_path = Path(hf_hub_download(args.hf_repo, "model.pt"))
        cfg_path = Path(hf_hub_download(args.hf_repo, "config.json"))
        cfg = BioHybridConfig.from_json(cfg_path)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    model = BioHybridForCausalLM(cfg).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()

    ids = torch.tensor([tok.encode(args.prompt, add_special_tokens=False)], device=device, dtype=torch.long)
    if args.zero_stp:
        # Run manual loop with zero_stp=True
        cur = ids.clone()
        for _ in range(args.max_new):
            logits = model._proj_head(model.forward_hidden(cur[:, -cfg.max_seq_len :], zero_stp=True)[:, -1, :]).float()
            nxt = logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=-1)
        out_ids = cur
    else:
        out_ids = model.generate(
            ids,
            max_new_tokens=args.max_new,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.rep_penalty,
            eos_token_id=int(tok.eos_token_id or 0),
        )

    print(tok.decode(out_ids[0].tolist()))


if __name__ == "__main__":
    main()
