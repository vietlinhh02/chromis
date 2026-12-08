#!/usr/bin/env python3
"""Pretraining entry point for DeltaKmer (Phase 0 smoke -> Phase 3 main long-context).

Supports:
  - Synthetic motif-planted DNA (--synthetic) for Phase 0 smoke verification.
  - Real FASTA genomic corpora (--fasta path/to/grch38.fa) with chromosome holdout.
  - Controlled ablation variant override (--variant transformer|pure_deltanet|hybrid_no_ple|deltakmer).
  - Automatic checkpoint saving & resuming (--resume).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from deltakmer.config import load_yaml_config
from deltakmer.data import apply_mlm_mask_ids, generate_synthetic_dna_batch, iter_fasta_sequences
from deltakmer.model import DeltaKmerForMaskedLM
from deltakmer.tokenizer import DNATokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def load_fasta_chunks(
    fasta_path: str,
    seq_len: int,
    val_chroms: set[str],
    max_chunks: int | None = None,
) -> tuple[list[list[int]], list[list[int]]]:
    tok = DNATokenizer()
    train_chunks: list[list[int]] = []
    val_chunks: list[list[int]] = []
    for chrom, seq in iter_fasta_sequences(fasta_path):
        is_val = chrom in val_chroms
        n = len(seq)
        for start in range(0, n - seq_len + 1, seq_len):
            sub = seq[start : start + seq_len]
            # Skip centromeric / assembly-gap chunks (>10% N)
            if (sub.count("N") + sub.count("n")) > 0.1 * seq_len:
                continue
            ids = tok.encode(sub)
            if is_val:
                val_chunks.append(ids)
            else:
                train_chunks.append(ids)
            if max_chunks is not None and (len(train_chunks) + len(val_chunks)) >= max_chunks:
                return train_chunks, val_chunks
    return train_chunks, val_chunks


def sample_mlm_batch(
    chunks: list[list[int]],
    batch_size: int,
    mask_prob: float,
    rng: random.Random,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inp_list = []
    lbl_list = []
    for _ in range(batch_size):
        seq = chunks[rng.randrange(len(chunks))]
        masked, labels = apply_mlm_mask_ids(seq, mask_prob=mask_prob, rng=rng)
        inp_list.append(masked)
        lbl_list.append(labels)
    return (
        torch.tensor(inp_list, dtype=torch.long, device=device),
        torch.tensor(lbl_list, dtype=torch.long, device=device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain DeltaKmer DNA Foundation Model")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--variant", default=None, help="Override model.variant")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps")
    parser.add_argument("--seq-len", type=int, default=None, help="Override training.seq_len")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic DNA for smoke test")
    parser.add_argument("--fasta", default=None, help="Path to reference genome FASTA (e.g. GRCh38)")
    parser.add_argument("--val-chroms", default="chr14,chr15", help="Comma-separated held-out chromosomes")
    parser.add_argument("--out-dir", default="checkpoints/run", help="Output dir for checkpoints & logs")
    parser.add_argument("--resume", default=None, help="Path to checkpoint .pt to resume from")
    args = parser.parse_args()

    exp_name, seed, model_cfg, train_cfg = load_yaml_config(args.config)
    if args.variant:
        model_cfg.variant = args.variant
        model_cfg.__post_init__()
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.seq_len is not None:
        train_cfg.seq_len = args.seq_len

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = train_cfg.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = DeltaKmerForMaskedLM(model_cfg).to(device)
    param_counts = model.backbone.count_parameters()
    print(f"[deltakmer] exp={exp_name} variant={model_cfg.variant} device={device} bf16={use_bf16}")
    print(f"[deltakmer] params={param_counts}")

    if args.synthetic or args.fasta is None:
        print("[deltakmer] Using synthetic motif-planted DNA dataset (smoke test mode).")
        train_chunks = generate_synthetic_dna_batch(256, train_cfg.seq_len, seed=seed)
        val_chunks = generate_synthetic_dna_batch(32, train_cfg.seq_len, seed=seed + 1)
    else:
        val_chroms = {c.strip() for c in args.val_chroms.split(",") if c.strip()}
        print(f"[deltakmer] Loading FASTA from {args.fasta} (val_chroms={sorted(val_chroms)})...")
        train_chunks, val_chunks = load_fasta_chunks(args.fasta, train_cfg.seq_len, val_chroms)
        print(f"[deltakmer] Loaded {len(train_chunks)} train chunks, {len(val_chunks)} val chunks.")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=train_cfg.weight_decay,
    )

    start_step = 0
    history: list[dict[str, float]] = []
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        history = ckpt.get("history", [])
        print(f"[deltakmer] Resumed from {args.resume} at step {start_step}")

    rng = random.Random(seed + start_step)
    t0 = time.time()
    tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum_steps * train_cfg.seq_len

    for step in range(start_step, train_cfg.max_steps):
        lr = get_lr(step, train_cfg.warmup_steps, train_cfg.max_steps, train_cfg.lr, train_cfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for _ in range(train_cfg.grad_accum_steps):
            inp, lbl = sample_mlm_batch(train_chunks, train_cfg.batch_size, train_cfg.mask_prob, rng, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(inp, labels=lbl)
                loss = out["loss"] / train_cfg.grad_accum_steps
            loss.backward()
            loss_accum += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
        optimizer.step()

        if (step + 1) % train_cfg.log_every == 0 or step == 0:
            elapsed = time.time() - t0
            kbp_s = ((step + 1 - start_step) * tokens_per_step) / max(elapsed, 1e-6) / 1000.0
            rec = {
                "step": step + 1,
                "train_loss": round(loss_accum, 5),
                "train_ppl": round(math.exp(min(loss_accum, 20.0)), 4),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "kbp_per_sec": round(kbp_s, 2),
            }
            history.append(rec)
            print(json.dumps(rec))

        if val_chunks and ((step + 1) % train_cfg.eval_every == 0 or (step + 1) == train_cfg.max_steps):
            model.eval()
            val_losses = []
            val_rng = random.Random(seed + 999)
            with torch.no_grad():
                for _ in range(min(8, max(1, len(val_chunks) // train_cfg.batch_size))):
                    inp, lbl = sample_mlm_batch(val_chunks, train_cfg.batch_size, train_cfg.mask_prob, val_rng, device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        val_losses.append(model(inp, labels=lbl)["loss"].item())
            vloss = sum(val_losses) / max(1, len(val_losses))
            print(json.dumps({"step": step + 1, "val_loss": round(vloss, 5), "val_ppl": round(math.exp(min(vloss, 20.0)), 4)}))

        if (step + 1) % train_cfg.save_every == 0 or (step + 1) == train_cfg.max_steps:
            ckpt_path = out_dir / f"step_{step + 1:06d}.pt"
            torch.save(
                {
                    "step": step + 1,
                    "model_cfg": asdict(model_cfg),
                    "train_cfg": asdict(train_cfg),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                },
                ckpt_path,
            )
            (out_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "experiment_name": exp_name,
                        "model_cfg": asdict(model_cfg),
                        "param_counts": param_counts,
                        "history": history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
