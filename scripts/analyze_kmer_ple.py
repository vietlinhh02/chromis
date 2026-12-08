#!/usr/bin/env python3
"""Interpretability analyzer for DeltaKmer RC-PLE k-mer tables.

Extracts per-layer gate magnitudes and top-norm 6-mers from a trained checkpoint
and checks enrichment of canonical biological regulatory motifs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from deltakmer.tokenizer import kmer_id_to_str

KNOWN_BIOLOGICAL_6MERS = {
    "TATAAA": "TATA box (core promoter)",
    "TTTATA": "TATA box (RC)",
    "AATAAA": "Poly-A signal",
    "TTTATT": "Poly-A signal (RC)",
    "GTAAGT": "5' splice donor consensus",
    "ACTTAC": "5' splice donor (RC)",
    "CGCGCG": "CpG island repeat",
    "GGGCGG": "Sp1 / GC box",
    "CCGCCC": "Sp1 / GC box (RC)",
    "CCAATC": "CAAT box motif",
    "TGACGT": "CREB binding core",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze learned RC-PLE k-mer motif tables.")
    parser.add_argument("--ckpt", required=True, help="Path to trained DeltaKmer .pt checkpoint")
    parser.add_argument("--top-k", type=int, default=20, help="Top k-mers per layer")
    parser.add_argument("--out-json", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    sd = ckpt["model"]

    report: dict[str, object] = {"checkpoint": str(args.ckpt), "layers": []}
    layer_idx = 0
    while f"backbone.layers.{layer_idx}.rc_ple.gate" in sd:
        gate = sd[f"backbone.layers.{layer_idx}.rc_ple.gate"].float()
        entry: dict[str, object] = {
            "layer": layer_idx,
            "gate_mean_abs": round(gate.abs().mean().item(), 5),
            "gate_l2": round(gate.norm().item(), 5),
            "top_6mers": [],
        }
        w6_key = f"backbone.layers.{layer_idx}.rc_ple.tables.6.weight"
        if w6_key in sd:
            w6 = sd[w6_key].float()  # [4097, ple_dim]
            norms = w6.norm(dim=-1)
            norms[0] = -1.0  # exclude UNK/MASK padding entry
            vals, idxs = torch.topk(norms, k=args.top_k)
            top_list = []
            for v, idx in zip(vals.tolist(), idxs.tolist()):
                kstr = kmer_id_to_str(idx, 6)
                top_list.append({
                    "kmer": kstr,
                    "l2_norm": round(v, 5),
                    "known_motif": KNOWN_BIOLOGICAL_6MERS.get(kstr, ""),
                })
            entry["top_6mers"] = top_list
        report["layers"].append(entry)
        layer_idx += 1

    text = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")
        print(f"[analyze] Saved motif report to {args.out_json}")
    else:
        print(text)


if __name__ == "__main__":
    main()
