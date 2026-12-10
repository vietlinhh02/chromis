#!/usr/bin/env python3
"""Pretraining entry point for DeltaKmer (Phase 0 smoke -> Phase 3 main long-context).

Supports:
  - Synthetic motif-planted DNA (--synthetic) for Phase 0 smoke verification.
  - Memory-mapped GRCh38 binary splits (--data-dir /content/data/grch38) prepared by
    scripts/prepare_grch38.py (zero RAM blowup for 3.1B bp).
  - Raw FASTA / FASTA.gz corpora (--fasta path/to/genome.fa[.gz]) with chromosome holdout.
  - Controlled ablation variant override:
      --variant transformer|bi_ssm|pure_deltanet|hybrid_no_ple|deltakmer
  - Gradient checkpointing (--grad-checkpoint) for 16k-32k+ bp training.
  - Automatic AMP (--amp auto|bf16|fp16|none) with GradScaler for fp16 (e.g., T4).
  - Full training resume (--resume) and progressive context extension (--resume-weights-only).
  - Structured JSON metric logging (experiments/logs/train_<run>.json).
  - Automatic checkpoint upload to private Hugging Face repo via scripts/hf_sync.py.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import mmap
import random
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from deltakmer.config import load_yaml_config
from deltakmer.data import generate_synthetic_dna_batch
from deltakmer.model import DeltaKmerForMaskedLM
from deltakmer.tokenizer import A_ID, C_ID, G_ID, MASK_ID, N_ID, T_ID

_TRANS_BYTES = bytearray([N_ID] * 256)
for _ch, _tid in (
    (ord("A"), A_ID),
    (ord("a"), A_ID),
    (ord("C"), C_ID),
    (ord("c"), C_ID),
    (ord("G"), G_ID),
    (ord("g"), G_ID),
    (ord("T"), T_ID),
    (ord("t"), T_ID),
):
    _TRANS_BYTES[_ch] = _tid
ASCII_TO_TOKEN_TABLE = bytes(_TRANS_BYTES)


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


def apply_mlm_mask_batch(
    input_ids: torch.Tensor,
    mask_prob: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized BERT-style 80/10/10 MLM masking on canonical bases {A, C, G, T}.

    Non-canonical tokens (PAD, MASK, N, BOS) are never masked and always get label -100.
    """
    device = input_ids.device
    canonical = (input_ids >= A_ID) & (input_ids <= T_ID)
    probs = torch.rand(input_ids.shape, device=device, generator=generator)
    selected = canonical & (probs < mask_prob)

    # Guarantee at least one masked position per batch if canonical bases exist
    if not selected.any() and canonical.any():
        first_idx = canonical.view(-1).nonzero(as_tuple=False)[0, 0]
        selected.view(-1)[first_idx] = True

    labels = torch.full_like(input_ids, -100)
    labels[selected] = input_ids[selected]

    masked = input_ids.clone()
    mode_u = torch.rand(input_ids.shape, device=device, generator=generator)

    # 80% -> [MASK]
    to_mask = selected & (mode_u < 0.8)
    masked[to_mask] = MASK_ID

    # 10% -> random canonical base in {A_ID, C_ID, G_ID, T_ID}
    to_rand = selected & (mode_u >= 0.8) & (mode_u < 0.9)
    if to_rand.any():
        rand_bases = torch.randint(
            A_ID,
            T_ID + 1,
            input_ids.shape,
            device=device,
            dtype=input_ids.dtype,
            generator=generator,
        )
        masked[to_rand] = rand_bases[to_rand]

    # Remaining 10% kept unchanged
    return masked, labels


class ChunkDataset:
    """Uniform interface for sampling fixed-length DNA chunks [B, L] of token IDs."""

    def __len__(self) -> int:
        raise NotImplementedError

    def sample_batch(self, batch_size: int, rng: random.Random) -> torch.Tensor:
        raise NotImplementedError

    def close(self) -> None:
        pass


class TensorChunkDataset(ChunkDataset):
    """In-memory compact uint8 tensor of [N, seq_len] token IDs."""

    def __init__(self, data_u8: torch.Tensor) -> None:
        self.data = data_u8  # [N, L], dtype=torch.uint8

    def __len__(self) -> int:
        return int(self.data.size(0))

    def sample_batch(self, batch_size: int, rng: random.Random) -> torch.Tensor:
        n = int(self.data.size(0))
        idxs = [rng.randrange(n) for _ in range(batch_size)]
        return self.data[idxs].to(dtype=torch.long)


class MmapGenomeDataset(ChunkDataset):
    """Zero-copy memory-mapped GRCh38 split (.bin + manifest.json) with non-N chunk index."""

    def __init__(
        self,
        bin_path: Path,
        chrom_records: list[dict[str, Any]],
        seq_len: int,
        max_n_frac: float = 0.10,
        max_chunks: int | None = None,
    ) -> None:
        self.seq_len = seq_len
        self._file = bin_path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.starts: list[int] = []

        max_n = int(max_n_frac * seq_len)
        for rec in chrom_records:
            c_off = int(rec["offset"])
            c_len = int(rec["length"])
            n_full = c_len // seq_len
            if n_full <= 0:
                continue
            # Scan chromosome in manageable batches of chunks to keep RAM tiny
            batch_chunks = max(1, (32 * 1024 * 1024) // seq_len)
            for c0 in range(0, n_full, batch_chunks):
                c1 = min(n_full, c0 + batch_chunks)
                n_here = c1 - c0
                byte_start = c_off + c0 * seq_len
                byte_end = byte_start + n_here * seq_len
                raw = memoryview(self._mm)[byte_start:byte_end]
                arr = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(n_here, seq_len)
                n_counts = (arr == N_ID).sum(dim=1)
                valid_rel = (n_counts <= max_n).nonzero(as_tuple=False).squeeze(-1).tolist()
                for idx in valid_rel:
                    self.starts.append(byte_start + idx * seq_len)
                    if max_chunks is not None and len(self.starts) >= max_chunks:
                        return

    def __len__(self) -> int:
        return len(self.starts)

    def sample_batch(self, batch_size: int, rng: random.Random) -> torch.Tensor:
        n = len(self.starts)
        buf = bytearray(batch_size * self.seq_len)
        L = self.seq_len
        mm = self._mm
        for b in range(batch_size):
            st = self.starts[rng.randrange(n)]
            buf[b * L : (b + 1) * L] = mm[st : st + L]
        return torch.frombuffer(buf, dtype=torch.uint8).view(batch_size, L).to(dtype=torch.long)

    def close(self) -> None:
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.close()
            self._mm = None
        if hasattr(self, "_file") and self._file is not None:
            self._file.close()
            self._file = None


def _iter_fasta_bytes(fasta_path: Path) -> Iterator[tuple[str, bytes]]:
    opener = gzip.open if str(fasta_path).endswith(".gz") else open
    header: str | None = None
    chunks: list[bytes] = []
    with opener(fasta_path, "rb") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(b">"):
                if header is not None:
                    yield header, b"".join(chunks)
                header = line[1:].split()[0].decode("ascii", errors="ignore")
                chunks = []
            else:
                chunks.append(line.translate(ASCII_TO_TOKEN_TABLE))
        if header is not None:
            yield header, b"".join(chunks)


def load_fasta_datasets(
    fasta_path: Path,
    seq_len: int,
    val_chroms: set[str],
    test_chroms: set[str],
    max_n_frac: float = 0.10,
    max_chunks: int | None = None,
) -> tuple[TensorChunkDataset, TensorChunkDataset]:
    """Load FASTA (.fa or .fa.gz) into compact uint8 train & val TensorChunkDatasets."""
    train_buf = bytearray()
    val_buf = bytearray()
    n_train = 0
    n_val = 0
    max_n = int(max_n_frac * seq_len)

    for chrom, encoded in _iter_fasta_bytes(fasta_path):
        if chrom in test_chroms:
            continue
        is_val = chrom in val_chroms
        total_len = len(encoded)
        for start in range(0, total_len - seq_len + 1, seq_len):
            sub = encoded[start : start + seq_len]
            if sub.count(N_ID) > max_n:
                continue
            if is_val:
                val_buf.extend(sub)
                n_val += 1
            else:
                train_buf.extend(sub)
                n_train += 1
            if max_chunks is not None and (n_train + n_val) >= max_chunks:
                break
        if max_chunks is not None and (n_train + n_val) >= max_chunks:
            break

    train_t = (
        torch.frombuffer(train_buf, dtype=torch.uint8).view(n_train, seq_len)
        if n_train > 0
        else torch.empty((0, seq_len), dtype=torch.uint8)
    )
    val_t = (
        torch.frombuffer(val_buf, dtype=torch.uint8).view(n_val, seq_len)
        if n_val > 0
        else torch.empty((0, seq_len), dtype=torch.uint8)
    )
    return TensorChunkDataset(train_t), TensorChunkDataset(val_t)


def _native_bf16_supported(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def resolve_amp(amp_arg: str, cfg_bf16: bool, device: torch.device) -> tuple[torch.dtype | None, bool, str]:
    """Return (autocast_dtype, use_grad_scaler, mode_str)."""
    if device.type != "cuda" or amp_arg == "none":
        return None, False, "fp32"

    bf16_ok = _native_bf16_supported(device)
    if amp_arg == "auto":
        if cfg_bf16 and bf16_ok:
            return torch.bfloat16, False, "bf16"
        return torch.float16, True, "fp16"
    if amp_arg == "bf16":
        if bf16_ok:
            return torch.bfloat16, False, "bf16"
        print("[deltakmer] WARNING: bf16 requested but GPU lacks native bf16 (sm<80); falling back to fp16 + GradScaler.")
        return torch.float16, True, "fp16"
    if amp_arg == "fp16":
        return torch.float16, True, "fp16"
    raise ValueError(f"Unsupported --amp value: {amp_arg}")


def enable_grad_checkpointing(model: DeltaKmerForMaskedLM) -> bool:
    """Enable gradient checkpointing on backbone across supported API conventions."""
    backbone = model.backbone
    if hasattr(backbone, "set_gradient_checkpointing"):
        backbone.set_gradient_checkpointing(True)
        return True
    if hasattr(backbone, "gradient_checkpointing_enable"):
        backbone.gradient_checkpointing_enable()
        return True
    if hasattr(backbone, "gradient_checkpointing"):
        backbone.gradient_checkpointing = True
        return True
    if hasattr(model.cfg, "gradient_checkpointing"):
        model.cfg.gradient_checkpointing = True
        return True
    return False


def detect_fla_active(model: DeltaKmerForMaskedLM) -> dict[str, Any]:
    """Inspect model layers to report whether flash-linear-attention Triton kernels are active."""
    fla_layers = 0
    deltanet_layers = 0
    for m in model.modules():
        cls_name = type(m).__name__
        if cls_name == "BiGatedDeltaNetMixer":
            deltanet_layers += 1
            sub = getattr(m, "gdn_5to3", None)
            if sub is not None and type(sub).__name__ != "ReferenceGatedDeltaNet":
                fla_layers += 1
    return {
        "deltanet_layers": deltanet_layers,
        "fla_active_layers": fla_layers,
        "fla_active": deltanet_layers > 0 and fla_layers == deltanet_layers,
    }


def collect_hardware_info(device: torch.device, amp_mode: str, grad_ckpt: bool, fla_info: dict[str, Any]) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "amp_mode": amp_mode,
        "grad_checkpointing": grad_ckpt,
        "fla": fla_info,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        info["gpu_cc"] = f"{props.major}.{props.minor}"
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return info


def write_metrics_json(paths: list[Path], payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2)
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(p)


def sync_hf_artifacts(
    files: list[Path],
    remote_prefix: str,
    repo_id: str,
    message: str,
) -> list[str]:
    """Upload checkpoints/metrics to private HF repo without ever logging tokens."""
    from hf_sync import upload_to_hf

    uploaded: list[str] = []
    prefix = remote_prefix.strip("/")
    for path in files:
        if not path.exists():
            continue
        remote_path = f"{prefix}/{path.name}" if prefix else path.name
        dest = upload_to_hf(local_path=path, remote_path=remote_path, repo_id=repo_id, message=message)
        uploaded.append(dest)
        print(f"[deltakmer] Uploaded {path.name} -> {dest}", flush=True)
    return uploaded


def prune_old_step_ckpts(out_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    step_ckpts = sorted(out_dir.glob("step_*.pt"))
    for old in step_ckpts[:-keep_last]:
        old.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain DeltaKmer DNA Foundation Model")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--variant",
        default=None,
        choices=["transformer", "bi_ssm", "pure_deltanet", "hybrid_no_ple", "deltakmer"],
        help="Override model.variant",
    )
    parser.add_argument(
        "--ple-injection-mode",
        default=None,
        choices=["per_layer", "input_only"],
        help="Override model.ple_injection_mode (per_layer | input_only)",
    )
    parser.add_argument("--run-name", default=None, help="Run name for logs & HF uploads")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps")
    parser.add_argument("--seq-len", type=int, default=None, help="Override training.seq_len")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override training.grad_accum_steps")
    parser.add_argument("--lr", type=float, default=None, help="Override training.lr")
    parser.add_argument("--min-lr", type=float, default=None, help="Override training.min_lr")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Override training.warmup_steps")
    parser.add_argument("--log-every", type=int, default=None, help="Override training.log_every")
    parser.add_argument("--eval-every", type=int, default=None, help="Override training.eval_every")
    parser.add_argument("--save-every", type=int, default=None, help="Override training.save_every")
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable activation/gradient checkpointing in DeltaKmerBackbone",
    )
    parser.add_argument(
        "--no-grad-checkpoint",
        action="store_true",
        help="Explicitly disable activation/gradient checkpointing (overrides YAML config)",
    )
    parser.add_argument(
        "--amp",
        default="auto",
        choices=["auto", "bf16", "fp16", "none"],
        help="Mixed-precision mode (default: auto -> bf16 if supported else fp16 on CUDA)",
    )
    parser.add_argument("--no-fla", action="store_true", help="Disable flash-linear-attention Triton kernels")

    # Data arguments
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic motif-planted DNA (smoke test)")
    parser.add_argument("--data-dir", default=None, help="GRCh38 prepared dir (manifest.json + *.bin)")
    parser.add_argument("--fasta", default=None, help="Path to reference genome FASTA (.fa or .fa.gz)")
    parser.add_argument("--val-chroms", default="chr20,chr21", help="Held-out val chromosomes for --fasta")
    parser.add_argument("--test-chroms", default="chr22", help="Held-out test chromosomes excluded from --fasta")
    parser.add_argument("--max-n-frac", type=float, default=0.10, help="Max N fraction per chunk")
    parser.add_argument("--max-chunks", type=int, default=None, help="Optional cap on loaded chunks")
    parser.add_argument("--val-batches", type=int, default=16, help="Number of validation batches per eval")

    # Output, resume & HF sync
    parser.add_argument("--out-dir", default="checkpoints/run", help="Output dir for checkpoints & metrics")
    parser.add_argument(
        "--log-json",
        default=None,
        help="Structured JSON log path (default: experiments/logs/train_<run_name>.json)",
    )
    parser.add_argument("--resume", default=None, help="Local checkpoint .pt to resume training state")
    parser.add_argument(
        "--resume-weights-only",
        default=None,
        help="Load model weights only (for progressive context extension: 4k -> 16k -> 32k)",
    )
    parser.add_argument(
        "--hf-resume-file",
        default=None,
        help="Remote file path in --hf-repo to download before resuming",
    )
    parser.add_argument(
        "--hf-upload-prefix",
        default=None,
        help="If set, automatically upload checkpoints & metrics to HF under this prefix",
    )
    parser.add_argument(
        "--hf-upload-every-save",
        action="store_true",
        help="Upload latest checkpoint & metrics on every --save-every interval (default: final only)",
    )
    parser.add_argument(
        "--hf-repo",
        default="your-hf-account/chromis-checkpoints",
        help="Private Hugging Face checkpoint repo",
    )
    parser.add_argument(
        "--keep-last-ckpts",
        type=int,
        default=2,
        help="Keep only last N step_*.pt checkpoints locally (latest.pt & best.pt always kept)",
    )
    args = parser.parse_args()

    exp_name, seed, model_cfg, train_cfg = load_yaml_config(args.config)
    if args.seed is not None:
        seed = args.seed
    if args.variant:
        model_cfg.variant = args.variant
    if args.ple_injection_mode is not None:
        model_cfg.ple_injection_mode = args.ple_injection_mode
    if args.variant or args.ple_injection_mode is not None:
        model_cfg.__post_init__()
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.seq_len is not None:
        train_cfg.seq_len = args.seq_len
        if model_cfg.max_seq_len < train_cfg.seq_len:
            model_cfg.max_seq_len = train_cfg.seq_len
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        train_cfg.grad_accum_steps = args.grad_accum_steps
    if args.lr is not None:
        train_cfg.lr = args.lr
    if args.min_lr is not None:
        train_cfg.min_lr = args.min_lr
    if args.warmup_steps is not None:
        train_cfg.warmup_steps = args.warmup_steps
    if args.log_every is not None:
        train_cfg.log_every = args.log_every
    if args.eval_every is not None:
        train_cfg.eval_every = args.eval_every
    if args.save_every is not None:
        train_cfg.save_every = args.save_every
    if args.no_grad_checkpoint and hasattr(model_cfg, "gradient_checkpointing"):
        model_cfg.gradient_checkpointing = False
    elif args.grad_checkpoint and hasattr(model_cfg, "gradient_checkpointing"):
        model_cfg.gradient_checkpointing = True

    run_name = args.run_name or f"{exp_name}_{model_cfg.variant}"
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler, amp_mode = resolve_amp(args.amp, train_cfg.bf16, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_json_path = (
        Path(args.log_json)
        if args.log_json
        else REPO_ROOT / "experiments" / "logs" / f"train_{run_name}.json"
    )
    metric_paths = [out_dir / "metrics.json"]
    if log_json_path.resolve() != (out_dir / "metrics.json").resolve():
        metric_paths.append(log_json_path)

    model = DeltaKmerForMaskedLM(model_cfg, prefer_fla=(not args.no_fla)).to(device)
    grad_ckpt_enabled = bool(getattr(model_cfg, "gradient_checkpointing", False))
    if args.grad_checkpoint:
        grad_ckpt_enabled = enable_grad_checkpointing(model)
        if not grad_ckpt_enabled:
            print("[deltakmer] WARNING: --grad-checkpoint requested but backbone does not expose a hook.")

    param_counts = model.backbone.count_parameters()
    param_counts["lm_head"] = sum(p.numel() for p in model.lm_head.parameters())
    param_counts["total_with_lm_head"] = sum(p.numel() for p in model.parameters())
    fla_info = detect_fla_active(model)
    hw_info = collect_hardware_info(device, amp_mode, grad_ckpt_enabled, fla_info)

    print(
        f"[deltakmer] run={run_name} variant={model_cfg.variant} device={device} "
        f"amp={amp_mode} grad_ckpt={grad_ckpt_enabled} fla={fla_info['fla_active']}",
        flush=True,
    )
    print(f"[deltakmer] params={param_counts}", flush=True)

    # Load dataset
    data_mode = "synthetic"
    train_ds: ChunkDataset
    val_ds: ChunkDataset

    if args.data_dir is not None and not args.synthetic:
        data_dir = Path(args.data_dir)
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        splits = manifest["splits"]
        if "train" not in splits:
            raise SystemExit(f"manifest.json at {data_dir} has no 'train' split (mode={manifest.get('mode')}).")
        data_mode = f"grch38_bin:{manifest.get('mode', 'unknown')}"
        print(f"[deltakmer] Indexing memory-mapped GRCh38 splits from {data_dir} (seq_len={train_cfg.seq_len})...", flush=True)
        train_ds = MmapGenomeDataset(
            bin_path=data_dir / splits["train"]["bin_file"],
            chrom_records=splits["train"]["chromosomes"],
            seq_len=train_cfg.seq_len,
            max_n_frac=args.max_n_frac,
            max_chunks=args.max_chunks,
        )
        if "val" in splits:
            val_ds = MmapGenomeDataset(
                bin_path=data_dir / splits["val"]["bin_file"],
                chrom_records=splits["val"]["chromosomes"],
                seq_len=train_cfg.seq_len,
                max_n_frac=args.max_n_frac,
                max_chunks=args.max_chunks,
            )
        else:
            val_ds = TensorChunkDataset(torch.empty((0, train_cfg.seq_len), dtype=torch.uint8))
        print(f"[deltakmer] Indexed {len(train_ds):,} train chunks, {len(val_ds):,} val chunks.", flush=True)
    elif args.fasta is not None and not args.synthetic:
        data_mode = "fasta"
        val_chroms = {c.strip() for c in args.val_chroms.split(",") if c.strip()}
        test_chroms = {c.strip() for c in args.test_chroms.split(",") if c.strip()}
        print(
            f"[deltakmer] Loading FASTA from {args.fasta} "
            f"(val={sorted(val_chroms)}, excluded_test={sorted(test_chroms)})...",
            flush=True,
        )
        train_ds, val_ds = load_fasta_datasets(
            fasta_path=Path(args.fasta),
            seq_len=train_cfg.seq_len,
            val_chroms=val_chroms,
            test_chroms=test_chroms,
            max_n_frac=args.max_n_frac,
            max_chunks=args.max_chunks,
        )
        print(f"[deltakmer] Loaded {len(train_ds):,} train chunks, {len(val_ds):,} val chunks.", flush=True)
    else:
        print("[deltakmer] Using synthetic motif-planted DNA dataset (smoke test mode).", flush=True)
        tr_list = generate_synthetic_dna_batch(256, train_cfg.seq_len, seed=seed)
        va_list = generate_synthetic_dna_batch(64, train_cfg.seq_len, seed=seed + 1)
        train_ds = TensorChunkDataset(torch.tensor(tr_list, dtype=torch.uint8))
        val_ds = TensorChunkDataset(torch.tensor(va_list, dtype=torch.uint8))

    if len(train_ds) == 0:
        raise SystemExit("Zero training chunks loaded! Check --data-dir / --fasta / --seq-len.")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=train_cfg.weight_decay,
    )

    # Optional HF checkpoint download before resume
    resume_path = args.resume
    if args.hf_resume_file:
        from hf_sync import download_from_hf

        downloaded = download_from_hf(
            local_dir=out_dir / "hf_resume",
            remote_file=args.hf_resume_file,
            repo_id=args.hf_repo,
        )
        print(f"[deltakmer] Downloaded resume checkpoint from HF -> {downloaded}", flush=True)
        if args.resume_weights_only:
            args.resume_weights_only = downloaded
        else:
            resume_path = downloaded

    start_step = 0
    tokens_seen = 0
    train_history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    best_val_loss: float | None = None
    rng = random.Random(seed)

    if args.resume_weights_only:
        ckpt = torch.load(args.resume_weights_only, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        print(
            f"[deltakmer] Loaded weights-only from {args.resume_weights_only} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )
    elif resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if use_scaler and "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt.get("tokens_seen", start_step * train_cfg.batch_size * train_cfg.grad_accum_steps * train_cfg.seq_len))
        train_history = list(ckpt.get("train_history", ckpt.get("history", [])))
        val_history = list(ckpt.get("val_history", []))
        best_val_loss = ckpt.get("best_val_loss", None)
        if "rng_state" in ckpt:
            rng.setstate(ckpt["rng_state"])
        else:
            rng = random.Random(seed + start_step)
        print(f"[deltakmer] Resumed full state from {resume_path} at step {start_step}", flush=True)

    tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum_steps * train_cfg.seq_len
    mask_gen = torch.Generator(device=device)
    mask_gen.manual_seed(seed + start_step + 10007)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.time()
    nan_detected = False
    status = "running"
    hf_uploads: list[str] = []

    def build_payload(cur_status: str) -> dict[str, Any]:
        wall_sec = round(time.time() - t0, 2)
        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
            if device.type == "cuda"
            else 0.0
        )
        init_loss = train_history[0]["train_loss"] if train_history else None
        final_loss = train_history[-1]["train_loss"] if train_history else None
        mean_kbp = (
            round(sum(r["kbp_per_sec"] for r in train_history) / len(train_history), 2)
            if train_history
            else 0.0
        )
        return {
            "run_name": run_name,
            "experiment_name": exp_name,
            "variant": model_cfg.variant,
            "seed": seed,
            "status": cur_status,
            "started_utc": started_utc,
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hardware": hw_info,
            "model_cfg": asdict(model_cfg),
            "train_cfg": asdict(train_cfg),
            "param_counts": param_counts,
            "data_summary": {
                "mode": data_mode,
                "train_chunks": len(train_ds),
                "val_chunks": len(val_ds),
                "tokens_per_step": tokens_per_step,
            },
            "train_history": train_history,
            "val_history": val_history,
            "hf_uploads": hf_uploads,
            "summary": {
                "final_step": train_history[-1]["step"] if train_history else start_step,
                "total_tokens_seen": tokens_seen,
                "init_train_loss": init_loss,
                "final_train_loss": final_loss,
                "best_val_loss": round(best_val_loss, 5) if best_val_loss is not None else None,
                "best_val_ppl": round(math.exp(min(best_val_loss, 20.0)), 4) if best_val_loss is not None else None,
                "total_wall_sec": wall_sec,
                "mean_kbp_per_sec": mean_kbp,
                "peak_vram_gb": peak_vram_gb,
                "nan_detected": nan_detected,
            },
        }

    def save_checkpoint(step_num: int, is_best: bool = False) -> Path:
        ckpt_obj = {
            "step": step_num,
            "tokens_seen": tokens_seen,
            "run_name": run_name,
            "experiment_name": exp_name,
            "seed": seed,
            "model_cfg": asdict(model_cfg),
            "train_cfg": asdict(train_cfg),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if use_scaler else None,
            "train_history": train_history,
            "val_history": val_history,
            "best_val_loss": best_val_loss,
            "rng_state": rng.getstate(),
        }
        step_path = out_dir / f"step_{step_num:06d}.pt"
        torch.save(ckpt_obj, step_path)
        latest_path = out_dir / "latest.pt"
        torch.save(ckpt_obj, latest_path)
        if is_best:
            torch.save(ckpt_obj, out_dir / "best.pt")
        prune_old_step_ckpts(out_dir, args.keep_last_ckpts)
        return step_path

    try:
        for step in range(start_step, train_cfg.max_steps):
            lr = get_lr(step, train_cfg.warmup_steps, train_cfg.max_steps, train_cfg.lr, train_cfg.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0

            for _ in range(train_cfg.grad_accum_steps):
                raw_batch = train_ds.sample_batch(train_cfg.batch_size, rng).to(device, non_blocking=True)
                inp, lbl = apply_mlm_mask_batch(raw_batch, train_cfg.mask_prob, generator=mask_gen)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype if amp_dtype is not None else torch.float32,
                    enabled=(amp_dtype is not None),
                ):
                    out = model(inp, labels=lbl)
                    loss = out["loss"] / train_cfg.grad_accum_steps

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                loss_accum += float(loss.detach().item())

            if not math.isfinite(loss_accum):
                nan_detected = True
                status = "failed_nan"
                write_metrics_json(metric_paths, build_payload(status))
                raise RuntimeError(f"Non-finite training loss ({loss_accum}) at step {step + 1}; aborting.")

            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item())
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            tokens_seen += tokens_per_step
            step_num = step + 1

            if step_num % train_cfg.log_every == 0 or step == start_step or step_num == train_cfg.max_steps:
                elapsed = time.time() - t0
                kbp_s = ((step_num - start_step) * tokens_per_step) / max(elapsed, 1e-6) / 1000.0
                peak_vram = (
                    round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                    if device.type == "cuda"
                    else 0.0
                )
                rec = {
                    "step": step_num,
                    "tokens_seen": tokens_seen,
                    "train_loss": round(loss_accum, 5),
                    "train_ppl": round(math.exp(min(loss_accum, 20.0)), 4),
                    "lr": lr,
                    "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
                    "kbp_per_sec": round(kbp_s, 2),
                    "elapsed_sec": round(elapsed, 2),
                    "peak_vram_gb": peak_vram,
                }
                train_history.append(rec)
                print(json.dumps(rec), flush=True)

            is_best = False
            if len(val_ds) > 0 and (step_num % train_cfg.eval_every == 0 or step_num == train_cfg.max_steps):
                model.eval()
                val_losses: list[float] = []
                val_rng = random.Random(seed + 999)
                val_mask_gen = torch.Generator(device=device)
                val_mask_gen.manual_seed(seed + 9999)
                n_val_batches = min(args.val_batches, max(1, len(val_ds) // train_cfg.batch_size))
                with torch.no_grad():
                    for _ in range(n_val_batches):
                        raw_v = val_ds.sample_batch(train_cfg.batch_size, val_rng).to(device, non_blocking=True)
                        inp_v, lbl_v = apply_mlm_mask_batch(raw_v, train_cfg.mask_prob, generator=val_mask_gen)
                        with torch.amp.autocast(
                            device_type=device.type,
                            dtype=amp_dtype if amp_dtype is not None else torch.float32,
                            enabled=(amp_dtype is not None),
                        ):
                            v_loss = float(model(inp_v, labels=lbl_v)["loss"].item())
                        val_losses.append(v_loss)
                vloss = sum(val_losses) / max(1, len(val_losses))
                if best_val_loss is None or vloss < best_val_loss:
                    best_val_loss = vloss
                    is_best = True
                vrec = {
                    "step": step_num,
                    "tokens_seen": tokens_seen,
                    "val_loss": round(vloss, 5),
                    "val_ppl": round(math.exp(min(vloss, 20.0)), 4),
                    "is_best": is_best,
                }
                val_history.append(vrec)
                print(json.dumps(vrec), flush=True)

            if step_num % train_cfg.save_every == 0 or step_num == train_cfg.max_steps or is_best:
                save_checkpoint(step_num, is_best=is_best)
                write_metrics_json(metric_paths, build_payload("running"))
                if args.hf_upload_prefix and args.hf_upload_every_save and (step_num % train_cfg.save_every == 0):
                    to_up = [out_dir / "latest.pt", out_dir / "metrics.json"]
                    if (out_dir / "best.pt").exists():
                        to_up.append(out_dir / "best.pt")
                    hf_uploads.extend(
                        sync_hf_artifacts(
                            files=to_up,
                            remote_prefix=args.hf_upload_prefix,
                            repo_id=args.hf_repo,
                            message=f"{run_name}: step {step_num}",
                        )
                    )

        status = "completed"
        write_metrics_json(metric_paths, build_payload(status))

        if args.hf_upload_prefix:
            final_files = [out_dir / "latest.pt", out_dir / "metrics.json"]
            if (out_dir / "best.pt").exists():
                final_files.append(out_dir / "best.pt")
            hf_uploads.extend(
                sync_hf_artifacts(
                    files=final_files,
                    remote_prefix=args.hf_upload_prefix,
                    repo_id=args.hf_repo,
                    message=f"{run_name}: final step {train_cfg.max_steps}",
                )
            )
            write_metrics_json(metric_paths, build_payload(status))

        print(f"[deltakmer] Completed {run_name}! Metrics written to {[str(p) for p in metric_paths]}", flush=True)
    finally:
        train_ds.close()
        val_ds.close()


if __name__ == "__main__":
    main()
