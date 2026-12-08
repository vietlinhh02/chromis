#!/usr/bin/env python3
"""Systems efficiency scaling benchmark for DeltaKmer and architecture baselines.

Measures forward latency (ms), forward+backward latency (ms), throughput (bp/s & kbp/s),
and peak CUDA VRAM (GB) across sequence lengths [1024, 4096, 16384, 32768, 65536, 131072]
for all five controlled ablation variants:
  - deltakmer       (3:1 Bi-Gated DeltaNet + Bi-Block-Sparse Attn + RC-PLE)
  - transformer     (B1: Dense Bi-Transformer)
  - bi_ssm          (B2: Bidirectional SSM / Caduceus-like)
  - pure_deltanet   (B3: Pure Bi-Gated DeltaNet)
  - hybrid_no_ple   (B4: 3:1 Hybrid without RC-PLE)

Catches CUDA Out-Of-Memory cleanly (`"oom": true`), frees allocator state between runs,
and writes structured JSON to `experiments/logs/bench_efficiency.json`.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from deltakmer.config import DeltaKmerConfig, load_yaml_config  # noqa: E402
from deltakmer.tokenizer import A_ID, MASK_ID, T_ID  # noqa: E402

DEFAULT_VARIANTS: list[str] = [
    "deltakmer",
    "transformer",
    "bi_ssm",
    "pure_deltanet",
    "hybrid_no_ple",
]

DEFAULT_LENGTHS: list[int] = [1024, 4096, 16384, 32768, 65536, 131072]


def is_oom_error(exc: BaseException) -> bool:
    """Detect CUDA/PyTorch out-of-memory exceptions across PyTorch versions."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "outofmemory" in name
        or "out of memory" in msg
        or "cuda error: out of memory" in msg
        or "cublas_status_alloc_failed" in msg
    )


def summarize_timings(samples_ms: list[float]) -> tuple[float, float]:
    """Return (mean, sample_std) in milliseconds."""
    if not samples_ms:
        return 0.0, 0.0
    mean = sum(samples_ms) / len(samples_ms)
    if len(samples_ms) == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in samples_ms) / (len(samples_ms) - 1)
    return mean, math.sqrt(var)


def check_fla_available() -> bool:
    return importlib.util.find_spec("fla") is not None


def _clear_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _make_synthetic_batch(batch_size: int, seq_len: int, device: Any) -> tuple[Any, Any]:
    import torch

    # Canonical bases A(3)..T(6) with ~15% masked tokens to exercise realistic MLM + RC-PLE path
    inp = torch.randint(A_ID, T_ID + 1, (batch_size, seq_len), dtype=torch.long, device=device)
    labels = torch.full_like(inp, -100)
    mask = torch.rand((batch_size, seq_len), device=device) < 0.15
    labels[mask] = inp[mask]
    inp[mask] = MASK_ID
    # Ensure at least one masked position so cross_entropy is never NaN
    if not mask.any():
        labels[0, 0] = inp[0, 0]
        inp[0, 0] = MASK_ID
    return inp, labels


def _enable_grad_checkpointing(model: Any, cfg: DeltaKmerConfig) -> bool:
    """Enable gradient checkpointing if supported by the current backbone implementation."""
    if hasattr(cfg, "gradient_checkpointing"):
        setattr(cfg, "gradient_checkpointing", True)
    if hasattr(cfg, "grad_checkpoint"):
        setattr(cfg, "grad_checkpoint", True)
    bb = getattr(model, "backbone", model)
    if hasattr(bb, "set_gradient_checkpointing"):
        bb.set_gradient_checkpointing(True)
        return True
    if hasattr(bb, "set_grad_checkpointing"):
        bb.set_grad_checkpointing(True)
        return True
    if hasattr(bb, "gradient_checkpointing"):
        bb.gradient_checkpointing = True
        return True
    if hasattr(bb, "grad_checkpoint"):
        bb.grad_checkpoint = True
        return True
    return False


def benchmark_single_point(
    base_cfg: DeltaKmerConfig,
    variant: str,
    seq_len: int,
    batch_size: int,
    warmup: int,
    iters: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    prefer_fla: bool,
    grad_checkpoint: bool,
) -> dict[str, Any]:
    """Run forward and forward+backward timing + peak VRAM measurement for one (variant, length)."""
    import torch

    from deltakmer.model import DeltaKmerForMaskedLM

    cfg = copy.deepcopy(base_cfg)
    cfg.variant = variant
    cfg.max_seq_len = max(cfg.max_seq_len, seq_len)
    if hasattr(cfg, "gradient_checkpointing"):
        setattr(cfg, "gradient_checkpointing", grad_checkpoint)
    if hasattr(cfg, "grad_checkpoint"):
        setattr(cfg, "grad_checkpoint", grad_checkpoint)
    cfg.__post_init__()

    result: dict[str, Any] = {
        "variant": variant,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "oom": False,
        "error": None,
    }

    model = None
    inp = None
    labels = None
    try:
        _clear_cuda()
        model = DeltaKmerForMaskedLM(cfg, prefer_fla=prefer_fla).to(device)
        gc_enabled = _enable_grad_checkpointing(model, cfg) if grad_checkpoint else False
        result["grad_checkpoint_active"] = gc_enabled
        result["param_counts"] = model.backbone.count_parameters()

        inp, labels = _make_synthetic_batch(batch_size, seq_len, device)

        # Warmup forward+backward passes
        model.train()
        for _ in range(warmup):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model(inp, labels=labels)["loss"]
            loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        # Timed forward-only passes (no_grad)
        fwd_times_ms: list[float] = []
        model.eval()
        with torch.no_grad():
            for _ in range(iters):
                if device.type == "cuda":
                    start_ev = torch.cuda.Event(enable_timing=True)
                    end_ev = torch.cuda.Event(enable_timing=True)
                    start_ev.record()
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        _ = model(inp)["logits"]
                    end_ev.record()
                    torch.cuda.synchronize()
                    fwd_times_ms.append(float(start_ev.elapsed_time(end_ev)))
                else:
                    t0 = time.perf_counter()
                    _ = model(inp)["logits"]
                    fwd_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # Timed forward+backward passes + peak VRAM measurement
        fwdbwd_times_ms: list[float] = []
        model.train()
        for _ in range(iters):
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    loss = model(inp, labels=labels)["loss"]
                loss.backward()
                end_ev.record()
                torch.cuda.synchronize()
                fwdbwd_times_ms.append(float(start_ev.elapsed_time(end_ev)))
            else:
                t0 = time.perf_counter()
                loss = model(inp, labels=labels)["loss"]
                loss.backward()
                fwdbwd_times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_alloc_gb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            if device.type == "cuda"
            else 0.0
        )
        peak_reserved_gb = (
            torch.cuda.max_memory_reserved(device) / (1024 ** 3)
            if device.type == "cuda"
            else 0.0
        )

        fwd_mean, fwd_std = summarize_timings(fwd_times_ms)
        fb_mean, fb_std = summarize_timings(fwdbwd_times_ms)
        total_bp = batch_size * seq_len
        bp_per_sec = total_bp / max(fb_mean / 1000.0, 1e-9)
        fwd_bp_per_sec = total_bp / max(fwd_mean / 1000.0, 1e-9)

        result.update(
            {
                "oom": False,
                "fwd_ms_mean": round(fwd_mean, 3),
                "fwd_ms_std": round(fwd_std, 3),
                "fwd_bwd_ms_mean": round(fb_mean, 3),
                "fwd_bwd_ms_std": round(fb_std, 3),
                "throughput_bp_per_sec": round(bp_per_sec, 2),
                "throughput_kbp_per_sec": round(bp_per_sec / 1000.0, 4),
                "fwd_throughput_bp_per_sec": round(fwd_bp_per_sec, 2),
                "fwd_throughput_kbp_per_sec": round(fwd_bp_per_sec / 1000.0, 4),
                "peak_vram_gb": round(peak_alloc_gb, 4),
                "peak_vram_reserved_gb": round(peak_reserved_gb, 4),
            }
        )
    except RuntimeError as exc:
        if is_oom_error(exc):
            result["oom"] = True
            result["error"] = str(exc).splitlines()[0]
            result["fwd_ms_mean"] = None
            result["fwd_bwd_ms_mean"] = None
            result["throughput_bp_per_sec"] = None
            result["throughput_kbp_per_sec"] = None
            result["peak_vram_gb"] = None
        else:
            raise
    finally:
        del model, inp, labels
        _clear_cuda()

    return result


def run_dry_run_checks(config_path: str, variants: list[str], lengths: list[int]) -> None:
    """Pure-Python validation of config, variant grid, OOM detector, and timing stats (0 GPU)."""
    exp_name, seed, base_cfg, _ = load_yaml_config(config_path)
    assert len(variants) >= 1 and len(lengths) >= 1
    assert all(L > 0 for L in lengths)

    # Verify OOM detection helper
    assert is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 12.00 GiB"))
    assert not is_oom_error(RuntimeError("shape mismatch"))

    # Verify timing summary math
    mean, std = summarize_timings([10.0, 12.0, 14.0])
    assert abs(mean - 12.0) < 1e-9 and abs(std - 2.0) < 1e-9

    # Verify config cloning & max_seq_len override for every variant
    checked_variants = []
    for v in variants:
        c = copy.deepcopy(base_cfg)
        c.variant = v
        c.max_seq_len = max(c.max_seq_len, max(lengths))
        c.__post_init__()
        checked_variants.append(
            {
                "variant": v,
                "use_rc_ple": c.use_rc_ple,
                "max_seq_len": c.max_seq_len,
                "layer0": c.layer_type(0),
                "layer3": c.layer_type(3) if c.n_layers > 3 else None,
            }
        )

    print(
        json.dumps(
            {
                "dry_run": "PASS",
                "config_path": config_path,
                "experiment_name": exp_name,
                "seed": seed,
                "lengths": lengths,
                "fla_available": check_fla_available(),
                "variants_checked": checked_variants,
            },
            indent=2,
        )
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark DeltaKmer latency, throughput (bp/s), and peak VRAM across 1k-131k bp."
    )
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "ablation_25m.yaml"),
        help="Model YAML config (default: configs/ablation_25m.yaml)",
    )
    parser.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help="Comma-separated model variants to benchmark",
    )
    parser.add_argument(
        "--lengths",
        default=",".join(str(x) for x in DEFAULT_LENGTHS),
        help="Comma-separated sequence lengths in bp",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size per benchmark step")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations before timing")
    parser.add_argument("--iters", type=int, default=10, help="Timed iterations per (variant, length)")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="AMP precision on CUDA")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing if supported")
    parser.add_argument("--no-fla", action="store_true", help="Disable flash-linear-attention Triton kernel")
    parser.add_argument(
        "--no-skip-after-oom",
        action="store_true",
        help="Attempt larger lengths even after a variant OOMs (default: mark larger lengths as OOM)",
    )
    parser.add_argument(
        "--out-json",
        default=str(REPO_ROOT / "experiments" / "logs" / "bench_efficiency.json"),
        help="Output JSON path (default: experiments/logs/bench_efficiency.json)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run pure-Python verification checks and exit")
    return parser


def _native_bf16_supported() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    lengths = sorted(int(x.strip()) for x in args.lengths.split(",") if x.strip())

    if args.dry_run:
        run_dry_run_checks(args.config, variants, lengths)
        return

    import torch

    exp_name, _, base_cfg, _ = load_yaml_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        if args.dtype == "bf16" and _native_bf16_supported():
            use_amp, amp_dtype = True, torch.bfloat16
        elif args.dtype in ("bf16", "fp16"):
            use_amp, amp_dtype = True, torch.float16
        else:
            use_amp, amp_dtype = False, torch.float32
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    else:
        use_amp, amp_dtype = False, torch.float32
        gpu_name = "cpu"
        gpu_vram_gb = 0.0

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config),
        "experiment_name": exp_name,
        "base_model_cfg": dataclasses.asdict(base_cfg),
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": gpu_vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "dtype": str(amp_dtype).replace("torch.", ""),
        "fla_available": check_fla_available(),
        "prefer_fla": not args.no_fla,
        "grad_checkpoint": args.grad_checkpoint,
        "batch_size": args.batch_size,
        "warmup": args.warmup,
        "iters": args.iters,
        "variants": variants,
        "lengths": lengths,
        "results": {},
        "records": [],
    }

    skip_after_oom = not args.no_skip_after_oom

    for variant in variants:
        report["results"][variant] = {}
        hit_oom = False
        for seq_len in lengths:
            if hit_oom and skip_after_oom:
                rec = {
                    "variant": variant,
                    "seq_len": seq_len,
                    "batch_size": args.batch_size,
                    "oom": True,
                    "skipped_after_prior_oom": True,
                    "error": "Skipped after OOM at shorter sequence length",
                    "fwd_ms_mean": None,
                    "fwd_bwd_ms_mean": None,
                    "throughput_bp_per_sec": None,
                    "throughput_kbp_per_sec": None,
                    "peak_vram_gb": None,
                }
                print(f"[bench] variant={variant:<14} L={seq_len:<7} OOM (skipped after prior OOM)")
            else:
                rec = benchmark_single_point(
                    base_cfg=base_cfg,
                    variant=variant,
                    seq_len=seq_len,
                    batch_size=args.batch_size,
                    warmup=args.warmup,
                    iters=args.iters,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    prefer_fla=not args.no_fla,
                    grad_checkpoint=args.grad_checkpoint,
                )
                if rec["oom"]:
                    hit_oom = True
                    print(f"[bench] variant={variant:<14} L={seq_len:<7} OOM ({rec['error']})")
                else:
                    print(
                        f"[bench] variant={variant:<14} L={seq_len:<7} "
                        f"fwd+bwd={rec['fwd_bwd_ms_mean']:8.2f} ms | "
                        f"{rec['throughput_kbp_per_sec']:8.2f} kbp/s | "
                        f"VRAM={rec['peak_vram_gb']:.3f} GB"
                    )

            report["results"][variant][str(seq_len)] = rec
            report["records"].append(rec)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[bench] Saved efficiency scaling benchmark to {out_path}")


if __name__ == "__main__":
    main()
