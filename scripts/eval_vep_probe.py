#!/usr/bin/env python3
"""Supervised Linear-Probe Long-Range Variant Effect Prediction (LRB VEP) Harness.

Evaluates whether 16k-32k bp genomic context improves biological variant effect prediction
over 1k-4k bp context using official `InstaDeepAI/genomics-long-range-benchmark` (LRB)
train/test splits (`variant_effect_causal_eqtl` and `variant_effect_pathogenic_clinvar`).

Key scientific properties:
  1. Zero train/val/test leakage: preserves official chromosome-disjoint LRB `test` splits
     (`chr9, chr10` for eQTL; `chr8` for ClinVar) and carves a disjoint chromosome-grouped
     (or stratified fallback) `validation` split strictly from `train`.
  2. Exact paired variant evaluation across `[1024, 4096, 16384, 32768]` bp: the identical
     variant set is center-cropped from the same GRCh38 locus across all context lengths,
     plus TSS-distance stratification (`<=4k`, `4k..16k`, `>16k`) for causal eQTLs.
  3. Exact RC-invariant variant-pair features `[h_ref, h_alt, h_alt - h_ref, h_alt * h_ref]`
     supporting both SNP-locus (`h_locus`) and sequence-pooled (`h_pool`) representations,
     with empirical `rc_flip_rate` and `rc_prob_max_abs_diff` verification under `(RC(ref), RC(alt))`.
  4. Supports BOTH DeltaKmer checkpoints (`--ckpt` / `--hf-remote-file`) AND published SOTA
     DNA foundation models (`--hf-baseline`: `ntv2_50m`, `dnabert2_117m`, `hyenadna_32k`,
     `caduceus_ps_131k`, etc., with Caduceus `rcps=True` channel folding and clean OOM /
     context-limit recording).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import gzip
import importlib.machinery
import importlib.util
import io
import json
import math
import mmap
import os
import random
import subprocess
import sys
import time
import types
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from deltakmer.tokenizer import (  # noqa: E402
    A_ID,
    C_ID,
    G_ID,
    N_ID,
    PAD_ID,
    T_ID,
    DNATokenizer,
    reverse_complement_str,
)

# ---------------------------------------------------------------------------
# LRB Task Registry & External SOTA Aliases
# ---------------------------------------------------------------------------

LRB_HF_REPO = "InstaDeepAI/genomics-long-range-benchmark"
UCSC_CHROM_BASE_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes"

LRB_TASK_SPECS: dict[str, dict[str, str]] = {
    "variant_effect_causal_eqtl": {
        "csv_path": "variant_effect_causal_eqtl/All_Tissues.csv",
        "label_col": "label",
    },
    "variant_effect_pathogenic_clinvar": {
        "csv_path": "variant_effect_pathogenic/vep_pathogenic_coding.csv",
        "label_col": "INT_LABEL",
    },
}

DEFAULT_VEP_TASKS: list[str] = [
    "variant_effect_causal_eqtl",
    "variant_effect_pathogenic_clinvar",
]
DEFAULT_CONTEXT_LENGTHS: list[int] = [1024, 4096, 16384, 32768]

HF_BASELINE_ALIASES: dict[str, str] = {
    "nt-v2-50m": "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
    "ntv2_50m": "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
    "nt-v2-100m": "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species",
    "ntv2_100m": "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species",
    "dnabert2": "zhihan1996/DNABERT-2-117M",
    "dnabert2_117m": "zhihan1996/DNABERT-2-117M",
    "caduceus-ps": "kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16",
    "caduceus_ps_131k": "kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16",
    "caduceus-ph": "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16",
    "hyenadna-small-32k": "LongSafari/hyenadna-small-32k-seqlen-hf",
    "hyenadna_32k": "LongSafari/hyenadna-small-32k-seqlen-hf",
    "hyenadna-tiny-1k": "LongSafari/hyenadna-tiny-1k-seqlen-hf",
}

_TOKEN_ID_TO_CHAR: dict[int, str] = {
    A_ID: "A",
    C_ID: "C",
    G_ID: "G",
    T_ID: "T",
    N_ID: "N",
}


def resolve_hf_baseline_id(name_or_repo: str) -> str:
    key = name_or_repo.strip()
    return HF_BASELINE_ALIASES.get(key.lower(), key)


# ---------------------------------------------------------------------------
# Pure-Python Metrics & Consistency Statistics
# ---------------------------------------------------------------------------

def compute_binary_auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    pos_scores = [float(s) for y, s in zip(y_true, scores) if int(y) == 1]
    neg_scores = [float(s) for y, s in zip(y_true, scores) if int(y) == 0]
    if not pos_scores or not neg_scores:
        return 0.5
    # O((N log N)) tie-aware Mann-Whitney U
    paired = sorted((float(s), int(y)) for y, s in zip(y_true, scores))
    n = len(paired)
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        j = i + 1
        val = paired[i][0]
        while j < n and paired[j][0] == val:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if paired[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    u = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return u / (n_pos * n_neg)


def compute_binary_auprc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    n_pos = sum(1 for y in y_true if int(y) == 1)
    if n_pos == 0:
        return 0.0
    paired = sorted(zip(scores, y_true), key=lambda x: (-float(x[0]), -int(x[1])))
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    for _, y in paired:
        if int(y) == 1:
            tp += 1
            precision = tp / (tp + fp)
            recall = tp / n_pos
            ap += precision * (recall - prev_recall)
            prev_recall = recall
        else:
            fp += 1
    return ap


def compute_binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    pos_probs: Sequence[float],
) -> dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "mcc": 0.0, "auroc": 0.5, "auprc": 0.0}
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if int(yt) == 1 and int(yp) == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if int(yt) == 0 and int(yp) == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if int(yt) == 0 and int(yp) == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if int(yt) == 1 and int(yp) == 0)

    acc = (tp + tn) / n
    f1_pos = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    f1_neg = (2.0 * tn) / max(1, 2 * tn + fn + fp)
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0.0 else 0.0

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "mcc": round(mcc, 6),
        "auroc": round(compute_binary_auroc(y_true, pos_probs), 6),
        "auprc": round(compute_binary_auprc(y_true, pos_probs), 6),
    }


def compute_rc_consistency(
    preds: Sequence[int],
    rc_preds: Sequence[int],
    pos_probs: Sequence[float],
    rc_pos_probs: Sequence[float],
) -> dict[str, float | int]:
    n = len(preds)
    if n == 0:
        return {
            "rc_flip_rate": 0.0,
            "rc_flip_count": 0,
            "rc_prob_max_abs_diff": 0.0,
            "rc_prob_mean_abs_diff": 0.0,
        }
    flips = sum(1 for a, b in zip(preds, rc_preds) if int(a) != int(b))
    diffs = [abs(float(p) - float(q)) for p, q in zip(pos_probs, rc_pos_probs)]
    return {
        "rc_flip_rate": round(flips / n, 6),
        "rc_flip_count": flips,
        "rc_prob_max_abs_diff": round(max(diffs), 8),
        "rc_prob_mean_abs_diff": round(sum(diffs) / len(diffs), 8),
    }


def summarize_seed_metrics(seed_results: Sequence[dict[str, float | int]]) -> dict[str, dict[str, float]]:
    if not seed_results:
        return {}
    t_crit_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    keys = sorted({k for r in seed_results for k in r.keys()})
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in seed_results if k in r and r[k] is not None and not math.isnan(float(r[k]))]
        if not vals:
            continue
        n = len(vals)
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / max(1, n - 1) if n > 1 else 0.0
        std = math.sqrt(var)
        half_ci = (t_crit_table.get(n - 1, 1.96) * std / math.sqrt(n)) if n > 1 else 0.0
        summary[k] = {
            "mean": round(mean, 6),
            "std": round(std, 6),
            "ci95_low": round(mean - half_ci, 6),
            "ci95_high": round(mean + half_ci, 6),
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
            "n_seeds": n,
        }
    return summary


# ---------------------------------------------------------------------------
# Official LRB CSV + GRCh38 Sequence Extraction (Zero Split Leakage)
# ---------------------------------------------------------------------------

def _download_with_retry(url: str, dest: Path, retries: int = 3, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_name(dest.name + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DeltaKmer-LRB-Probe/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out_f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out_f.write(chunk)
            tmp.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def fetch_lrb_task_csv(task_name: str, cache_dir: Path) -> Path:
    if task_name not in LRB_TASK_SPECS:
        raise ValueError(f"Unknown LRB task '{task_name}'. Supported: {sorted(LRB_TASK_SPECS)}")
    rel = LRB_TASK_SPECS[task_name]["csv_path"]
    dest = cache_dir / "lrb_csv" / rel
    url = f"https://huggingface.co/datasets/{LRB_HF_REPO}/resolve/main/{rel}"
    return _download_with_retry(url, dest)


def _normalize_chrom(chrom: str) -> str:
    c = chrom.strip()
    return c if c.startswith("chr") else f"chr{c}"


def parse_lrb_csv_records(task_name: str, csv_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse official LRB CSV into disjoint `(train_records, test_records)`."""
    if task_name not in LRB_TASK_SPECS:
        raise ValueError(f"Unknown LRB task '{task_name}'")
    lbl_col = LRB_TASK_SPECS[task_name]["label_col"]
    train_recs: list[dict[str, Any]] = []
    test_recs: list[dict[str, Any]] = []

    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ref = row.get("REF", "").strip().upper()
            alt = row.get("ALT", "").strip().upper()
            # Keep clean biallelic SNVs matching LRB SNP classification setup
            if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT" or ref == alt:
                continue
            split = row.get("split", "").strip().lower()
            chrom = _normalize_chrom(row.get("CHROM", ""))
            pos1 = int(float(row["POS"]))
            lbl = int(float(row[lbl_col]))
            tss_raw = row.get("distance_to_nearest_TSS", "")
            dist_tss = int(abs(float(tss_raw))) if tss_raw not in ("", None) else None
            rec: dict[str, Any] = {
                "chrom": chrom,
                "pos": pos1,
                "ref": ref,
                "alt": alt,
                "label": lbl,
                "tissue": row.get("tissue", ""),
                "dist_tss": dist_tss,
            }
            if split == "train":
                train_recs.append(rec)
            elif split == "test":
                test_recs.append(rec)

    if not train_recs or not test_recs:
        raise RuntimeError(f"Task '{task_name}' CSV {csv_path} yielded empty splits (train={len(train_recs)}, test={len(test_recs)}).")
    return train_recs, test_recs


def split_train_val_records(
    train_recs: Sequence[dict[str, Any]],
    val_ratio: float = 0.1,
    seed: int = 42,
    mode: str = "chrom",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Carve a strictly disjoint validation set from official LRB `train` records.

    When `mode == 'chrom'` and multiple chromosomes exist, holds out whole chromosomes
    nearest `val_ratio` (with both binary classes present), guaranteeing zero chromosome AND
    zero variant overlap across train, val, and test. Falls back cleanly to stratified split
    if only one chromosome is present.
    """
    if len(train_recs) < 2:
        raise ValueError("Need >=2 training records to carve validation split.")

    by_chrom: dict[str, list[dict[str, Any]]] = {}
    for rec in train_recs:
        by_chrom.setdefault(rec["chrom"], []).append(rec)

    if mode == "chrom" and len(by_chrom) >= 3:
        target_val = max(1, int(round(len(train_recs) * val_ratio)))
        chroms = sorted(by_chrom.keys())
        rng = random.Random(seed)
        rng.shuffle(chroms)
        val_chroms: set[str] = set()
        val_count = 0
        for ch in chroms:
            has_both_classes = len({r["label"] for r in train_recs if r["chrom"] in val_chroms}) >= 2
            if val_count >= target_val and len(val_chroms) >= 1 and has_both_classes:
                break
            if len(val_chroms) + 1 >= len(chroms):
                break
            val_chroms.add(ch)
            val_count += len(by_chrom[ch])
        tr = [r for r in train_recs if r["chrom"] not in val_chroms]
        va = [r for r in train_recs if r["chrom"] in val_chroms]
        if (
            tr
            and va
            and len({r["label"] for r in tr}) >= 2
            and len({r["label"] for r in va}) >= 2
        ):
            return tr, va, f"chrom_disjoint({','.join(sorted(val_chroms))})"

    # Stratified fallback
    rng = random.Random(seed)
    by_lbl: dict[int, list[dict[str, Any]]] = {}
    for r in train_recs:
        by_lbl.setdefault(int(r["label"]), []).append(r)
    tr_out: list[dict[str, Any]] = []
    va_out: list[dict[str, Any]] = []
    for lbl in sorted(by_lbl.keys()):
        items = list(by_lbl[lbl])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) > 1 else 0
        va_out.extend(items[:n_val])
        tr_out.extend(items[n_val:])
    rng.shuffle(tr_out)
    rng.shuffle(va_out)
    return tr_out, va_out, "stratified_disjoint"


def _stratified_subsample(
    recs: Sequence[dict[str, Any]],
    limit: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    if limit is None or len(recs) <= limit:
        return list(recs)
    rng = random.Random(seed)
    by_lbl: dict[int, list[dict[str, Any]]] = {}
    for r in recs:
        by_lbl.setdefault(int(r["label"]), []).append(r)
    total = len(recs)
    chosen: list[dict[str, Any]] = []
    remaining_pool: list[dict[str, Any]] = []
    for lbl in sorted(by_lbl.keys()):
        pool = list(by_lbl[lbl])
        rng.shuffle(pool)
        take = max(1, int(round(limit * len(pool) / total))) if limit >= len(by_lbl) else 0
        take = min(take, len(pool))
        chosen.extend(pool[:take])
        remaining_pool.extend(pool[take:])
    if len(chosen) > limit:
        rng.shuffle(chosen)
        chosen = chosen[:limit]
    elif len(chosen) < limit and remaining_pool:
        rng.shuffle(remaining_pool)
        chosen.extend(remaining_pool[: limit - len(chosen)])
    rng.shuffle(chosen)
    return chosen


def assert_disjoint_splits(
    train_recs: Sequence[dict[str, Any]],
    val_recs: Sequence[dict[str, Any]],
    test_recs: Sequence[dict[str, Any]],
) -> None:
    def _keys(rs: Sequence[dict[str, Any]]) -> set[tuple[str, int, str, str]]:
        return {(r["chrom"], int(r["pos"]), r["ref"], r["alt"]) for r in rs}

    k_tr, k_va, k_te = _keys(train_recs), _keys(val_recs), _keys(test_recs)
    if k_tr & k_va:
        raise AssertionError(f"Train/Val overlap detected: {len(k_tr & k_va)} variants")
    if k_tr & k_te:
        raise AssertionError(f"Train/Test overlap detected: {len(k_tr & k_te)} variants")
    if k_va & k_te:
        raise AssertionError(f"Val/Test overlap detected: {len(k_va & k_te)} variants")


class GRCh38WindowReader:
    """Fast GRCh38 chromosome window extractor supporting:
    1) Prepared uint8 `.bin` + `manifest.json` (`scripts/prepare_grch38.py`),
    2) Local single FASTA/FASTA.gz (`--fasta`),
    3) On-demand cached UCSC per-chromosome `.fa.gz` downloads.
    """

    def __init__(
        self,
        cache_dir: Path,
        grch38_dir: Path | None = None,
        fasta_path: Path | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.grch38_dir = grch38_dir
        self.fasta_path = fasta_path
        self._bin_index: dict[str, tuple[Path, int, int]] = {}
        self._mmaps: dict[Path, tuple[Any, mmap.mmap]] = {}
        self._fasta_seqs: dict[str, str] = {}
        self._pyfaidx: Any = None

        if grch38_dir is not None and (grch38_dir / "manifest.json").is_file():
            manifest = json.loads((grch38_dir / "manifest.json").read_text(encoding="utf-8"))
            for split_name, split_info in (manifest.get("splits") or {}).items():
                bin_path = grch38_dir / f"{split_name}.bin"
                if not bin_path.is_file():
                    continue
                for rec in split_info.get("chromosomes", []):
                    chrom = _normalize_chrom(str(rec["chrom"]))
                    self._bin_index[chrom] = (bin_path, int(rec["offset"]), int(rec["length"]))

        if fasta_path is not None and fasta_path.is_file():
            if not str(fasta_path).endswith(".gz"):
                try:
                    from pyfaidx import Fasta  # type: ignore

                    self._pyfaidx = Fasta(str(fasta_path), one_based_attributes=False, as_raw=True)
                except Exception:
                    self._pyfaidx = None

    def _get_mmap(self, bin_path: Path) -> mmap.mmap:
        if bin_path not in self._mmaps:
            fh = bin_path.open("rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmaps[bin_path] = (fh, mm)
        return self._mmaps[bin_path][1]

    def _preload_fasta_chroms(self, needed_chroms: set[str]) -> None:
        missing = needed_chroms - set(self._fasta_seqs.keys())
        if not missing or self.fasta_path is None or not self.fasta_path.is_file():
            return
        opener = gzip.open if str(self.fasta_path).endswith(".gz") else open
        cur_chrom: str | None = None
        chunks: list[str] = []
        with opener(self.fasta_path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if s.startswith(">"):
                    if cur_chrom is not None and cur_chrom in missing:
                        self._fasta_seqs[cur_chrom] = "".join(chunks).upper()
                        missing.discard(cur_chrom)
                        if not missing:
                            break
                    cur_chrom = _normalize_chrom(s[1:].split()[0])
                    chunks = []
                elif cur_chrom in missing:
                    chunks.append(s)
            if cur_chrom is not None and cur_chrom in missing:
                self._fasta_seqs[cur_chrom] = "".join(chunks).upper()

    def _load_ucsc_chrom(self, chrom: str) -> str:
        if chrom in self._fasta_seqs:
            return self._fasta_seqs[chrom]
        gz_path = self.cache_dir / "hg38_chroms" / f"{chrom}.fa.gz"
        _download_with_retry(f"{UCSC_CHROM_BASE_URL}/{chrom}.fa.gz", gz_path, retries=3, timeout=90)
        parts: list[str] = []
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line and not line.startswith(">"):
                    parts.append(line.strip())
        seq = "".join(parts).upper()
        self._fasta_seqs[chrom] = seq
        return seq

    def ensure_chromosomes(self, chroms: set[str]) -> None:
        unresolved = {c for c in chroms if c not in self._bin_index and c not in self._fasta_seqs}
        if self._pyfaidx is not None:
            unresolved = {c for c in unresolved if c not in self._pyfaidx}
        if unresolved and self.fasta_path is not None and self.fasta_path.is_file() and self._pyfaidx is None:
            self._preload_fasta_chroms(unresolved)

    def extract_window(self, chrom: str, pos1: int, context_len: int) -> str:
        """Extract `context_len` bp centered at 1-based `pos1` (`pos0 = pos1 - 1` at `context_len // 2`)."""
        chrom_n = _normalize_chrom(chrom)
        pos0 = pos1 - 1
        half = context_len // 2
        start = pos0 - half
        end = start + context_len

        if chrom_n in self._bin_index:
            bin_path, c_off, c_len = self._bin_index[chrom_n]
            mm = self._get_mmap(bin_path)
            pad_l = max(0, -start)
            pad_r = max(0, end - c_len)
            s_clamped = max(0, start)
            e_clamped = min(c_len, end)
            raw = mm[c_off + s_clamped : c_off + e_clamped] if e_clamped > s_clamped else b""
            mid = "".join(_TOKEN_ID_TO_CHAR.get(b, "N") for b in raw)
            return ("N" * pad_l) + mid + ("N" * pad_r)

        if self._pyfaidx is not None and chrom_n in self._pyfaidx:
            c_obj = self._pyfaidx[chrom_n]
            c_len = len(c_obj)
            pad_l = max(0, -start)
            pad_r = max(0, end - c_len)
            s_clamped = max(0, start)
            e_clamped = min(c_len, end)
            mid = str(c_obj[s_clamped:e_clamped]).upper() if e_clamped > s_clamped else ""
            return ("N" * pad_l) + mid + ("N" * pad_r)

        seq = self._fasta_seqs.get(chrom_n)
        if seq is None:
            seq = self._load_ucsc_chrom(chrom_n)
        c_len = len(seq)
        pad_l = max(0, -start)
        pad_r = max(0, end - c_len)
        s_clamped = max(0, start)
        e_clamped = min(c_len, end)
        mid = seq[s_clamped:e_clamped] if e_clamped > s_clamped else ""
        return ("N" * pad_l) + mid + ("N" * pad_r)

    def close(self) -> None:
        for fh, mm in self._mmaps.values():
            try:
                mm.close()
            finally:
                fh.close()
        self._mmaps.clear()
        self._fasta_seqs.clear()


def attach_max_context_sequences(
    records: Sequence[dict[str, Any]],
    reader: GRCh38WindowReader,
    max_context_len: int,
    strict_ref: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Attach centered `(ref_seq, alt_seq)` of length `max_context_len` to variant records."""
    reader.ensure_chromosomes({r["chrom"] for r in records})
    half = max_context_len // 2
    out: list[dict[str, Any]] = []
    ref_matches = 0
    ref_mismatches = 0

    for rec in records:
        ref_win = reader.extract_window(rec["chrom"], int(rec["pos"]), max_context_len)
        center_base = ref_win[half]
        if center_base == rec["ref"]:
            ref_matches += 1
        else:
            ref_mismatches += 1
            if strict_ref:
                continue
        alt_win = ref_win[:half] + rec["alt"] + ref_win[half + 1 :]
        item = dict(rec)
        item["ref_seq"] = ref_win
        item["alt_seq"] = alt_win
        out.append(item)

    return out, {"ref_matches": ref_matches, "ref_mismatches": ref_mismatches}


def slice_variant_window(ref_full: str, alt_full: str, context_len: int) -> tuple[str, str]:
    """Center-crop a `(ref_full, alt_full)` pair to `context_len` around the SNP at `len // 2`."""
    n = len(ref_full)
    if context_len == n:
        return ref_full, alt_full
    if context_len > n:
        pad_total = context_len - n
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l
        return ("N" * pad_l) + ref_full + ("N" * pad_r), ("N" * pad_l) + alt_full + ("N" * pad_r)
    center = n // 2
    half = context_len // 2
    start = center - half
    end = start + context_len
    return ref_full[start:end], alt_full[start:end]


# ---------------------------------------------------------------------------
# Checkpoint & HuggingFace SOTA Model Loading
# ---------------------------------------------------------------------------

def resolve_checkpoint_path(
    ckpt: str | None,
    hf_remote_file: str | None,
    hf_repo: str,
    cache_dir: Path,
) -> Path | None:
    if ckpt:
        p = Path(ckpt)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p
    if hf_remote_file:
        dst_dir = cache_dir / "ckpts"
        dst_dir.mkdir(parents=True, exist_ok=True)
        local_target = dst_dir / hf_remote_file
        if local_target.exists():
            return local_target
        hf_sync = REPO_ROOT / "scripts" / "hf_sync.py"
        cmd = [
            sys.executable,
            str(hf_sync),
            "--repo",
            hf_repo,
            "download",
            "--remote-file",
            hf_remote_file,
            "--local-dir",
            str(dst_dir),
        ]
        subprocess.run(cmd, check=True)
        if local_target.exists():
            return local_target
        matches = list(dst_dir.rglob(Path(hf_remote_file).name))
        if matches:
            return matches[0]
        raise FileNotFoundError(f"Downloaded HF checkpoint missing under {dst_dir}")
    return None


def _load_deltakmer_backbone(
    ckpt_path: Path | None,
    fallback_yaml: str | None,
    variant_override: str | None,
    max_seq_len: int,
    prefer_fla: bool,
    grad_checkpoint: bool,
) -> Any:
    import torch
    from deltakmer.config import DeltaKmerConfig, load_yaml_config
    from deltakmer.model import DeltaKmerBackbone

    ckpt_obj: dict[str, Any] = {}
    if ckpt_path is not None:
        try:
            ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt_obj = torch.load(ckpt_path, map_location="cpu")

    valid_fields = {f.name for f in dataclasses.fields(DeltaKmerConfig)}
    if "model_cfg" in ckpt_obj and isinstance(ckpt_obj["model_cfg"], dict):
        cfg = DeltaKmerConfig(**{k: v for k, v in ckpt_obj["model_cfg"].items() if k in valid_fields})
    elif fallback_yaml:
        _, _, cfg, _ = load_yaml_config(fallback_yaml)
    else:
        raise ValueError("Provide --ckpt/--hf-remote-file with model_cfg or --config fallback YAML.")

    if variant_override:
        cfg.variant = variant_override
        cfg.__post_init__()
    if cfg.max_seq_len < max_seq_len:
        cfg.max_seq_len = max_seq_len
    if grad_checkpoint:
        cfg.gradient_checkpointing = True

    backbone = DeltaKmerBackbone(cfg, prefer_fla=prefer_fla)
    if ckpt_obj:
        raw_sd = ckpt_obj.get("model", ckpt_obj)
        if any(k.startswith("backbone.") for k in raw_sd.keys()):
            raw_sd = {k[len("backbone.") :]: v for k, v in raw_sd.items() if k.startswith("backbone.")}
        missing, unexpected = backbone.load_state_dict(raw_sd, strict=False)
        if missing or unexpected:
            print(f"[vep_probe] backbone load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    return backbone


def _patch_hf_cached_triton_modules() -> None:
    import importlib

    modules_root = Path.home() / ".cache" / "huggingface" / "modules" / "transformers_modules"
    if not modules_root.exists():
        return
    patched_files: set[str] = set()
    for fp in modules_root.rglob("flash_attn_triton.py"):
        try:
            txt = fp.read_text(encoding="utf-8")
            patched = (
                txt.replace("tl.dot(q, k, trans_b=True)", "tl.dot(q, tl.trans(k))")
                .replace("tl.dot(do, v, trans_b=True)", "tl.dot(do, tl.trans(v))")
                .replace("tl.dot(k, q, trans_b=True)", "tl.dot(k, tl.trans(q))")
                .replace("tl.dot(p.to(do.dtype), do, trans_a=True)", "tl.dot(tl.trans(p.to(do.dtype)), do)")
                .replace("tl.dot(ds, q, trans_a=True)", "tl.dot(tl.trans(ds), q)")
            )
            if patched != txt:
                fp.write_text(patched, encoding="utf-8")
                patched_files.add(str(fp.resolve()))
        except Exception:
            pass
    if patched_files:
        for mod in list(sys.modules.values()):
            mf = getattr(mod, "__file__", None)
            if mf and str(Path(mf).resolve()) in patched_files:
                try:
                    importlib.reload(mod)
                except Exception:
                    pass


def _ensure_hf_mamba_shim() -> None:
    if "mamba_ssm" in sys.modules:
        return
    try:
        if importlib.util.find_spec("mamba_ssm") is not None:
            return
    except ValueError:
        pass

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _norm_core(x: Any, weight: Any, bias: Any, residual: Any = None, prenorm: bool = False,
                   residual_in_fp32: bool = False, eps: float = 1e-5, is_rms: bool = True) -> Any:
        if residual is not None:
            x = x + residual
        out_res = x.float() if residual_in_fp32 else x
        if is_rms:
            xf = x.float()
            normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
            if bias is not None:
                normed = normed + bias.float()
            normed = normed.to(weight.dtype)
        else:
            normed = F.layer_norm(x.to(weight.dtype), (x.shape[-1],), weight, bias, eps=eps)
        return (normed, out_res) if prenorm else normed

    class _ShimRMSNorm(nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-5, device: Any = None, dtype: Any = None) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
            self.register_parameter("bias", None)

        def forward(self, x: Any, residual: Any = None, prenorm: bool = False, residual_in_fp32: bool = False) -> Any:
            return _norm_core(x, self.weight, self.bias, residual=residual, prenorm=prenorm,
                              residual_in_fp32=residual_in_fp32, eps=self.eps, is_rms=True)

    def rms_norm_fn(x: Any, weight: Any, bias: Any, residual: Any = None, prenorm: bool = False,
                    residual_in_fp32: bool = False, eps: float = 1e-5) -> Any:
        return _norm_core(x, weight, bias, residual=residual, prenorm=prenorm,
                          residual_in_fp32=residual_in_fp32, eps=eps, is_rms=True)

    def layer_norm_fn(x: Any, weight: Any, bias: Any, residual: Any = None, prenorm: bool = False,
                      residual_in_fp32: bool = False, eps: float = 1e-5) -> Any:
        return _norm_core(x, weight, bias, residual=residual, prenorm=prenorm,
                          residual_in_fp32=residual_in_fp32, eps=eps, is_rms=False)

    def _chunked_ssm_scan(u: Any, dt: Any, A: Any, B: Any, C: Any, D: Any, chunk_size: int = 256) -> Any:
        bsz, seq_len, d_in = u.shape
        if seq_len == 0:
            return u.float() * D.float()
        d_state = A.shape[1]
        u_f, dt_f, A_f, B_f, C_f = u.float(), dt.float(), A.float(), B.float(), C.float()
        h_prev = torch.zeros((bsz, d_in, d_state), dtype=torch.float32, device=u.device)
        max_win = max(chunk_size, ((16384 // max(1, bsz)) // chunk_size) * chunk_size)
        ys: list[Any] = []
        for w0 in range(0, seq_len, max_win):
            w1 = min(seq_len, w0 + max_win)
            w_len = w1 - w0
            n_chunks = (w_len + chunk_size - 1) // chunk_size
            pad = n_chunks * chunk_size - w_len
            u_w = F.pad(u_f[:, w0:w1], (0, 0, 0, pad)) if pad else u_f[:, w0:w1]
            dt_w = F.pad(dt_f[:, w0:w1], (0, 0, 0, pad)) if pad else dt_f[:, w0:w1]
            B_w = F.pad(B_f[:, w0:w1], (0, 0, 0, pad)) if pad else B_f[:, w0:w1]
            C_w = F.pad(C_f[:, w0:w1], (0, 0, 0, pad)) if pad else C_f[:, w0:w1]
            u_k = u_w.view(bsz, n_chunks, chunk_size, d_in)
            dt_k = dt_w.view(bsz, n_chunks, chunk_size, d_in)
            B_k = B_w.view(bsz, n_chunks, chunk_size, d_state)
            C_k = C_w.view(bsz, n_chunks, chunk_size, d_state)
            a_p = torch.exp(dt_k.unsqueeze(-1) * A_f)
            b_p = (dt_k * u_k).unsqueeze(-1) * B_k.unsqueeze(3)
            stride = 1
            while stride < chunk_size:
                a_next, b_next = a_p.clone(), b_p.clone()
                b_next[:, :, stride:] = a_p[:, :, stride:] * b_p[:, :, :-stride] + b_p[:, :, stride:]
                a_next[:, :, stride:] = a_p[:, :, stride:] * a_p[:, :, :-stride]
                a_p, b_p = a_next, b_next
                stride <<= 1
            a_end, b_end = a_p[:, :, -1], b_p[:, :, -1]
            carries = [h_prev]
            cur = h_prev
            for k in range(n_chunks):
                cur = a_end[:, k] * cur + b_end[:, k]
                if k + 1 < n_chunks:
                    carries.append(cur)
            h_prev = cur
            h_k = b_p + a_p * torch.stack(carries, dim=1).unsqueeze(2)
            ys.append((h_k * C_k.unsqueeze(3)).sum(dim=-1).reshape(bsz, n_chunks * chunk_size, d_in)[:, :w_len])
        return torch.cat(ys, dim=1) + u_f * D.float()

    _triton_scan_kernel = None
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _mamba_scan_fwd_kernel(
            u_ptr,
            dt_ptr,
            A_ptr,
            B_ptr,
            C_ptr,
            D_ptr,
            y_ptr,
            seq_len,
            d_in,
            d_state,
            grid_d,
            BLOCK_D: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid = tl.program_id(0).to(tl.int64)
            b_idx = pid // grid_d
            d_start = (pid % grid_d) * BLOCK_D
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < d_in
            n_offs = tl.arange(0, BLOCK_N)
            n_mask = n_offs < d_state
            dn_mask = d_mask[:, None] & n_mask[None, :]

            A_val = tl.load(A_ptr + d_offs[:, None].to(tl.int64) * d_state + n_offs[None, :], mask=dn_mask, other=0.0)
            D_val = tl.load(D_ptr + d_offs, mask=d_mask, other=0.0)
            h = tl.zeros((BLOCK_D, BLOCK_N), dtype=tl.float32)

            u_base = b_idx * seq_len * d_in + d_offs
            bc_base = b_idx * seq_len * d_state + n_offs
            for t in range(seq_len):
                u_t = tl.load(u_ptr + u_base + t * d_in, mask=d_mask, other=0.0)
                dt_t = tl.load(dt_ptr + u_base + t * d_in, mask=d_mask, other=0.0)
                b_t = tl.load(B_ptr + bc_base + t * d_state, mask=n_mask, other=0.0)
                c_t = tl.load(C_ptr + bc_base + t * d_state, mask=n_mask, other=0.0)
                a_t = tl.exp(dt_t[:, None] * A_val)
                bu_t = (dt_t * u_t)[:, None] * b_t[None, :]
                h = h * a_t + bu_t
                y_t = tl.sum(h * c_t[None, :], axis=1) + u_t * D_val
                tl.store(y_ptr + u_base + t * d_in, y_t, mask=d_mask)

        _triton_scan_kernel = _mamba_scan_fwd_kernel
    except Exception:
        _triton_scan_kernel = None

    def _triton_ssm_scan(u: Any, dt: Any, A: Any, B: Any, C: Any, D: Any) -> Any:
        bsz, seq_len, d_in = u.shape
        if seq_len == 0:
            return u.float() * D.float()
        d_state = A.shape[1]
        u_f = u.float().contiguous()
        dt_f = dt.float().contiguous()
        A_f = A.float().contiguous()
        B_f = B.float().contiguous()
        C_f = C.float().contiguous()
        D_f = D.float().contiguous()
        y_f = torch.empty_like(u_f)
        BLOCK_D = 8
        BLOCK_N = triton.next_power_of_2(d_state)
        grid_d = triton.cdiv(d_in, BLOCK_D)
        _triton_scan_kernel[(bsz * grid_d,)](
            u_f, dt_f, A_f, B_f, C_f, D_f, y_f,
            seq_len, d_in, d_state, grid_d,
            BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
        )
        return y_f

    class _ShimMamba(nn.Module):
        def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                     dt_rank: Any = "auto", bias: bool = False, conv_bias: bool = True,
                     layer_idx: Any = None, device: Any = None, dtype: Any = None, **kwargs: Any) -> None:
            super().__init__()
            self.d_model, self.d_state, self.d_conv, self.expand = d_model, d_state, d_conv, expand
            self.d_inner = int(expand * d_model)
            self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
            self.layer_idx = layer_idx
            fk = {"device": device, "dtype": dtype}
            self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias, **fk)
            self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, bias=conv_bias, kernel_size=d_conv,
                                    groups=self.d_inner, padding=d_conv - 1, **fk)
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **fk)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **fk)
            A = torch.arange(1, d_state + 1, dtype=torch.float32, device=device).unsqueeze(0).expand(self.d_inner, -1).contiguous()
            self.A_log = nn.Parameter(torch.log(A))
            self.D = nn.Parameter(torch.ones(self.d_inner, device=device, dtype=torch.float32))
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **fk)

        def forward(self, hidden_states: Any, inference_params: Any = None) -> Any:
            seq_len = hidden_states.shape[1]
            x, z = self.in_proj(hidden_states).chunk(2, dim=-1)
            x = F.silu(self.conv1d(x.transpose(1, 2))[..., :seq_len].transpose(1, 2))
            dt_raw, B, C = torch.split(self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = F.softplus(self.dt_proj(dt_raw))
            A = -torch.exp(self.A_log.float())
            if _triton_scan_kernel is not None and x.is_cuda and not (torch.is_grad_enabled() and (x.requires_grad or dt.requires_grad)):
                y = _triton_ssm_scan(x, dt, A, B, C, self.D)
            else:
                y = _chunked_ssm_scan(x, dt, A, B, C, self.D)
            return self.out_proj(y.to(hidden_states.dtype) * F.silu(z))

    class _ShimBlock(nn.Module):
        def __init__(self, dim: int, mixer_cls: Any, norm_cls: Any = nn.LayerNorm,
                     fused_add_norm: bool = False, residual_in_fp32: bool = False, **kwargs: Any) -> None:
            super().__init__()
            self.residual_in_fp32, self.fused_add_norm = residual_in_fp32, fused_add_norm
            self.mixer = mixer_cls(dim)
            self.norm = norm_cls(dim)

        def forward(self, hidden_states: Any, residual: Any = None, inference_params: Any = None) -> tuple[Any, Any]:
            if not self.fused_add_norm:
                residual = (hidden_states + residual) if residual is not None else hidden_states
                hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
                if self.residual_in_fp32:
                    residual = residual.to(torch.float32)
            else:
                fn = rms_norm_fn if isinstance(self.norm, _ShimRMSNorm) else layer_norm_fn
                hidden_states, residual = fn(hidden_states, self.norm.weight, self.norm.bias,
                                             residual=residual, prenorm=True, residual_in_fp32=self.residual_in_fp32,
                                             eps=self.norm.eps)
            return self.mixer(hidden_states, inference_params=inference_params), residual

    def _mk(name: str, pkg: bool = False) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=pkg)
        if pkg:
            m.__path__ = []
        return m

    pkg = _mk("mamba_ssm", True)
    mods = _mk("mamba_ssm.modules", True)
    m_simple = _mk("mamba_ssm.modules.mamba_simple")
    m_simple.Mamba, m_simple.Block = _ShimMamba, _ShimBlock
    m_blk = _mk("mamba_ssm.modules.block")
    m_blk.Block = _ShimBlock
    mods.mamba_simple, mods.block = m_simple, m_blk
    ops = _mk("mamba_ssm.ops", True)
    tri = _mk("mamba_ssm.ops.triton", True)
    ln1 = _mk("mamba_ssm.ops.triton.layernorm")
    ln1.RMSNorm, ln1.rms_norm_fn, ln1.layer_norm_fn = _ShimRMSNorm, rms_norm_fn, layer_norm_fn
    ln2 = _mk("mamba_ssm.ops.triton.layer_norm")
    ln2.RMSNorm, ln2.rms_norm_fn, ln2.layer_norm_fn = _ShimRMSNorm, rms_norm_fn, layer_norm_fn
    tri.layernorm, tri.layer_norm = ln1, ln2
    ops.triton = tri
    pkg.modules, pkg.ops = mods, ops
    for name, mod in [
        ("mamba_ssm", pkg), ("mamba_ssm.modules", mods), ("mamba_ssm.modules.mamba_simple", m_simple),
        ("mamba_ssm.modules.block", m_blk), ("mamba_ssm.ops", ops), ("mamba_ssm.ops.triton", tri),
        ("mamba_ssm.ops.triton.layernorm", ln1), ("mamba_ssm.ops.triton.layer_norm", ln2),
    ]:
        sys.modules[name] = mod
    print(
        f"[vep_probe:hf] Registered mamba_ssm shim (triton_scan={_triton_scan_kernel is not None}).",
        flush=True,
    )


def _load_hf_encoder_and_tok(repo_id: str, trust_remote_code: bool) -> tuple[Any, Any]:
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    _ensure_hf_mamba_shim()
    _patch_hf_cached_triton_modules()
    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=trust_remote_code)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(repo_id, trust_remote_code=trust_remote_code)
    if not hasattr(cfg, "pad_token_id") or cfg.pad_token_id is None:
        cfg.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    if not hasattr(cfg, "is_decoder"):
        cfg.is_decoder = False
    if not hasattr(cfg, "rope_theta"):
        cfg.rope_theta = 10000.0

    auto_map = getattr(cfg, "auto_map", None) or {}
    if isinstance(auto_map, dict) and "AutoModel" not in auto_map and "AutoModelForMaskedLM" in auto_map:
        try:
            lm = AutoModelForMaskedLM.from_pretrained(repo_id, config=cfg, trust_remote_code=trust_remote_code)
        except ValueError:
            cls = get_class_from_dynamic_module(auto_map["AutoModelForMaskedLM"], repo_id)
            _patch_hf_cached_triton_modules()
            lm = cls.from_pretrained(repo_id, config=cfg, trust_remote_code=trust_remote_code)
        _patch_hf_cached_triton_modules()
        return getattr(lm, "base_model", lm), tok

    try:
        enc = AutoModel.from_pretrained(repo_id, config=cfg, trust_remote_code=trust_remote_code)
    except ValueError:
        if isinstance(auto_map, dict) and "AutoModel" in auto_map:
            cls = get_class_from_dynamic_module(auto_map["AutoModel"], repo_id)
            _patch_hf_cached_triton_modules()
            enc = cls.from_pretrained(repo_id, config=cfg, trust_remote_code=trust_remote_code)
        else:
            raise
    _patch_hf_cached_triton_modules()
    return enc, tok


def _hf_resolve_max_tokens(tok: Any, cfg: Any) -> int | None:
    candidates: list[int] = []
    uses_alibi = hasattr(cfg, "alibi_starting_size")
    raw_fields = [getattr(tok, "model_max_length", None), getattr(cfg, "max_seq_len", None)]
    if not uses_alibi:
        raw_fields.append(getattr(cfg, "max_position_embeddings", None))
    for raw in raw_fields:
        if isinstance(raw, int) and 0 < raw < 1_000_000:
            candidates.append(raw)
    return min(candidates) if candidates else None


# ---------------------------------------------------------------------------
# RC-Invariant Variant-Pair Feature Extraction & Linear Probe
# ---------------------------------------------------------------------------

def combine_variant_pair_features(
    h_locus_ref: Any,
    h_locus_alt: Any,
    h_pool_ref: Any,
    h_pool_alt: Any,
    feature_repr: str = "locus_pool",
) -> Any:
    """Build exact RC-invariant `[h_ref, h_alt, h_alt - h_ref, h_alt * h_ref]` features."""
    import torch

    def _pair_block(r: Any, a: Any) -> Any:
        return torch.cat([r, a, a - r, a * r], dim=-1)

    if feature_repr == "locus":
        return _pair_block(h_locus_ref, h_locus_alt)
    if feature_repr == "pool":
        return _pair_block(h_pool_ref, h_pool_alt)
    if feature_repr == "locus_pool":
        return torch.cat([_pair_block(h_locus_ref, h_locus_alt), _pair_block(h_pool_ref, h_pool_alt)], dim=-1)
    raise ValueError(f"Unknown feature_repr: {feature_repr}")


def _find_diff_span(ref_ids: Sequence[int], alt_ids: Sequence[int]) -> tuple[list[int], list[int]]:
    n_r, n_a = len(ref_ids), len(alt_ids)
    lim = min(n_r, n_a)
    pre = 0
    while pre < lim and int(ref_ids[pre]) == int(alt_ids[pre]):
        pre += 1
    suf = 0
    while suf < (lim - pre) and int(ref_ids[n_r - 1 - suf]) == int(alt_ids[n_a - 1 - suf]):
        suf += 1
    return list(range(pre, n_r - suf)), list(range(pre, n_a - suf))


def _is_cuda_oom(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and ("out of memory" in str(exc).lower())


def extract_deltakmer_pair_features(
    backbone: Any,
    pairs: Sequence[tuple[str, str]],
    context_len: int,
    max_tokens_per_batch: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    feature_repr: str = "locus_pool",
) -> Any:
    """Extract exact RC-invariant `(locus, pool)` pair features from DeltaKmerBackbone."""
    import torch

    n = len(pairs)
    if n == 0:
        return torch.empty((0, 0), dtype=torch.float32)

    tok = DNATokenizer()
    backbone.eval()
    bs = max(1, min(64, max_tokens_per_batch // max(1, context_len)))
    out_feats: list[Any] = []

    i = 0
    while i < n:
        end = min(n, i + bs)
        chunk = pairs[i:end]
        try:
            ref_ids = torch.tensor([tok.encode(r) for r, _ in chunk], dtype=torch.long, device=device)
            alt_ids = torch.tensor([tok.encode(a) for _, a in chunk], dtype=torch.long, device=device)
            # Detect differing SNP position per item dynamically so RC(x) moves diff_pos -> L-1-diff_pos!
            diff_mask = (ref_ids != alt_ids).float()  # [B, L]
            has_diff = diff_mask.sum(dim=1, keepdim=True) > 0
            fallback = torch.zeros_like(diff_mask)
            fallback[:, ref_ids.shape[1] // 2] = 1.0
            loc_weights = torch.where(has_diff, diff_mask, fallback)
            loc_weights = loc_weights / loc_weights.sum(dim=1, keepdim=True).clamp(min=1.0)

            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                rf, rr = backbone(ref_ids)
                hr = 0.5 * (rf + rr)
                af, ar = backbone(alt_ids)
                ha = 0.5 * (af + ar)

            hr_f, ha_f = hr.float(), ha.float()
            w = loc_weights.unsqueeze(-1)
            h_loc_r = (hr_f * w).sum(dim=1)
            h_loc_a = (ha_f * w).sum(dim=1)
            h_pool_r = hr_f.mean(dim=1)
            h_pool_a = ha_f.mean(dim=1)
            feats = combine_variant_pair_features(h_loc_r, h_loc_a, h_pool_r, h_pool_a, feature_repr)
            out_feats.append(feats.cpu())
            i = end
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_cuda_oom(exc):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)

    return torch.cat(out_feats, dim=0)


class _ContextLimitExceeded(RuntimeError):
    pass


def extract_hf_pair_features(
    encoder: Any,
    tok: Any,
    pairs: Sequence[tuple[str, str]],
    context_len: int,
    max_tokens_per_batch: int,
    max_model_tokens: int | None,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    feature_repr: str = "locus_pool",
) -> Any:
    """Extract pair features from a HuggingFace DNA backbone with RCPS folding & max-len checks."""
    import inspect
    import torch

    n = len(pairs)
    if n == 0:
        return torch.empty((0, 0), dtype=torch.float32)

    encoder.eval()
    sig_params = inspect.signature(encoder.forward).parameters
    is_rcps = bool(getattr(getattr(encoder, "config", None), "rcps", False))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    def _encode_side(seqs: Sequence[str]) -> tuple[list[list[int]], Any, Any]:
        raw_ids = [tok.encode(s, add_special_tokens=True) for s in seqs]
        max_t = max((len(x) for x in raw_ids), default=1)
        if max_model_tokens is not None and max_t > max_model_tokens:
            raise _ContextLimitExceeded(f"Token length {max_t} exceeds model limit {max_model_tokens}")
        ids = torch.full((len(raw_ids), max_t), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(raw_ids), max_t), dtype=torch.long, device=device)
        for bi, row in enumerate(raw_ids):
            if row:
                ids[bi, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
                mask[bi, : len(row)] = 1
        return raw_ids, ids, mask

    def _forward_fold(ids: Any, mask: Any) -> Any:
        kw: dict[str, Any] = {"input_ids": ids}
        if "attention_mask" in sig_params:
            kw["attention_mask"] = mask
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = encoder(**kw)
            hidden = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out[0])
            if is_rcps and hidden.shape[-1] % 2 == 0:
                half = hidden.shape[-1] // 2
                hidden = 0.5 * (hidden[..., :half] + torch.flip(hidden[..., half:], dims=[-1]))
        return hidden.float()

    bs = max(1, min(64, max_tokens_per_batch // max(1, context_len)))
    out_feats: list[Any] = []
    i = 0
    while i < n:
        end = min(n, i + bs)
        chunk = pairs[i:end]
        try:
            r_list, r_ids, r_mask = _encode_side([r for r, _ in chunk])
            a_list, a_ids, a_mask = _encode_side([a for _, a in chunk])
            hr = _forward_fold(r_ids, r_mask)
            ha = _forward_fold(a_ids, a_mask)

            rm = r_mask.unsqueeze(-1).float()
            am = a_mask.unsqueeze(-1).float()
            h_pool_r = (hr * rm).sum(dim=1) / rm.sum(dim=1).clamp(min=1.0)
            h_pool_a = (ha * am).sum(dim=1) / am.sum(dim=1).clamp(min=1.0)

            loc_r_rows = []
            loc_a_rows = []
            for bi in range(len(chunk)):
                r_span, a_span = _find_diff_span(r_list[bi], a_list[bi])
                if r_span:
                    loc_r_rows.append(hr[bi, r_span].mean(dim=0))
                else:
                    loc_r_rows.append(h_pool_r[bi])
                if a_span:
                    loc_a_rows.append(ha[bi, a_span].mean(dim=0))
                else:
                    loc_a_rows.append(h_pool_a[bi])
            h_loc_r = torch.stack(loc_r_rows, dim=0)
            h_loc_a = torch.stack(loc_a_rows, dim=0)
            feats = combine_variant_pair_features(h_loc_r, h_loc_a, h_pool_r, h_pool_a, feature_repr)
            out_feats.append(feats.cpu())
            i = end
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_cuda_oom(exc):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)

    return torch.cat(out_feats, dim=0)


def run_vep_linear_probe_seed(
    x_train: Any,
    y_train: Sequence[int],
    x_val: Any,
    y_val: Sequence[int],
    x_test: Any,
    y_test: Sequence[int],
    seed: int,
    device: Any,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    x_test_rc: Any = None,
    test_dist_tss: Sequence[int | None] | None = None,
) -> dict[str, Any]:
    """Train a binary linear probe strictly on train-standardized variant features."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Strict train-only standardization (zero val/test leakage)
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True).clamp(min=1e-6)
    xtr = ((x_train - mean) / std).to(device)
    xva = ((x_val - mean) / std).to(device)
    xte = ((x_test - mean) / std).to(device)
    ytr = torch.tensor(y_train, dtype=torch.long, device=device)

    head = nn.Linear(xtr.shape[1], 2).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    best_epoch = 0
    n_train = xtr.shape[0]

    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            val_logits = head(xva)
            val_probs = F.softmax(val_logits, dim=-1)[:, 1].cpu().tolist()
            val_preds = val_logits.argmax(dim=-1).cpu().tolist()
        val_m = compute_binary_metrics(y_val, val_preds, val_probs)
        score = val_m["auroc"] + 1e-4 * val_m["auprc"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    with torch.no_grad():
        te_logits = head(xte)
        te_probs = F.softmax(te_logits, dim=-1)[:, 1].cpu().tolist()
        te_preds = te_logits.argmax(dim=-1).cpu().tolist()

    metrics = compute_binary_metrics(y_test, te_preds, te_probs)
    if x_test_rc is not None:
        xte_rc = ((x_test_rc - mean) / std).to(device)
        with torch.no_grad():
            rc_logits = head(xte_rc)
            rc_probs = F.softmax(rc_logits, dim=-1)[:, 1].cpu().tolist()
            rc_preds = rc_logits.argmax(dim=-1).cpu().tolist()
        metrics.update(compute_rc_consistency(te_preds, rc_preds, te_probs, rc_probs))

    tss_bins: dict[str, Any] = {}
    if test_dist_tss is not None and any(d is not None for d in test_dist_tss):
        bins = {
            "proximal_le_4k": lambda d: d <= 4096,
            "medium_4k_to_16k": lambda d: 4096 < d <= 16384,
            "distal_gt_16k": lambda d: d > 16384,
        }
        for bname, pred_fn in bins.items():
            idxs = [idx for idx, d in enumerate(test_dist_tss) if d is not None and pred_fn(int(d))]
            if idxs:
                by = [y_test[idx] for idx in idxs]
                bp = [te_preds[idx] for idx in idxs]
                bprob = [te_probs[idx] for idx in idxs]
                if len(set(by)) >= 2:
                    bm = compute_binary_metrics(by, bp, bprob)
                    tss_bins[bname] = {"n": len(idxs), "auroc": bm["auroc"], "auprc": bm["auprc"]}
                else:
                    tss_bins[bname] = {"n": len(idxs), "auroc": None, "auprc": None}

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_auroc": round(best_score, 6),
        "test_metrics": metrics,
        "tss_bins": tss_bins,
    }


# ---------------------------------------------------------------------------
# Pure-Python Dry-Run Verification
# ---------------------------------------------------------------------------

def run_dry_run_checks() -> None:
    # 1. Verify center-cropping & RC coordinate involution across [1024, 4096, 16384, 32768]
    rng = random.Random(42)
    full_ref_list = [rng.choice("ACGT") for _ in range(32768)]
    full_ref_list[16384] = "G"
    full_alt_list = list(full_ref_list)
    full_alt_list[16384] = "A"
    full_ref = "".join(full_ref_list)
    full_alt = "".join(full_alt_list)

    for ctx in DEFAULT_CONTEXT_LENGTHS:
        r_w, a_w = slice_variant_window(full_ref, full_alt, ctx)
        assert len(r_w) == ctx and len(a_w) == ctx
        diffs = [i for i in range(ctx) if r_w[i] != a_w[i]]
        assert diffs == [ctx // 2], f"Expected SNP at {ctx // 2}, got {diffs}"
        rc_r = reverse_complement_str(r_w)
        rc_a = reverse_complement_str(a_w)
        rc_diffs = [i for i in range(ctx) if rc_r[i] != rc_a[i]]
        assert rc_diffs == [ctx - 1 - (ctx // 2)]

    # 2. Verify chromosome-disjoint train/val/test splitting & zero overlap
    fake_train = [
        {"chrom": f"chr{(i % 10) + 1}", "pos": 1000 + i, "ref": "A", "alt": "G", "label": (i // 10) % 2}
        for i in range(100)
    ]
    fake_test = [
        {"chrom": "chr22", "pos": 5000 + i, "ref": "C", "alt": "T", "label": i % 2}
        for i in range(20)
    ]
    tr, va, mode = split_train_val_records(fake_train, val_ratio=0.1, seed=42, mode="chrom")
    assert tr and va and mode.startswith("chrom_disjoint(")
    assert not ({r["chrom"] for r in tr} & {r["chrom"] for r in va})
    assert_disjoint_splits(tr, va, fake_test)

    # 3. Verify exact AUROC, AUPRC, RC consistency, and optional Torch RC invariance of [h_ref, h_alt, h_alt-h_ref, h_alt*h_ref]
    m = compute_binary_metrics([0, 0, 1, 1], [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["auroc"] == 1.0 and m["auprc"] == 1.0 and m["mcc"] == 1.0
    rc_c = compute_rc_consistency([0, 1, 1], [0, 1, 1], [0.1, 0.8, 0.9], [0.1, 0.8, 0.9])
    assert rc_c["rc_flip_rate"] == 0.0

    torch_rc_diff: float | None = None
    if importlib.util.find_spec("torch") is not None:
        import torch
        from deltakmer.config import DeltaKmerConfig
        from deltakmer.model import DeltaKmerBackbone

        torch.manual_seed(0)
        cfg = DeltaKmerConfig(
            variant="deltakmer", d_model=16, n_layers=4, n_heads=2,
            sparse_block_size=16, sparse_top_k_blocks=2, ple_dim=8, max_seq_len=512,
        )
        bb = DeltaKmerBackbone(cfg, prefer_fla=False).eval()
        r_s, a_s = slice_variant_window(full_ref, full_alt, 128)
        f_fwd = extract_deltakmer_pair_features(
            bb, [(r_s, a_s)], 128, 1024, torch.device("cpu"), False, torch.float32, "locus_pool"
        )
        f_rc = extract_deltakmer_pair_features(
            bb,
            [(reverse_complement_str(r_s), reverse_complement_str(a_s))],
            128,
            1024,
            torch.device("cpu"),
            False,
            torch.float32,
            "locus_pool",
        )
        torch_rc_diff = float((f_fwd - f_rc).abs().max().item())
        assert torch_rc_diff < 1e-5, f"Pair feature RC invariance violated: {torch_rc_diff}"

    print(
        json.dumps(
            {
                "dry_run": "PASS",
                "tasks": DEFAULT_VEP_TASKS,
                "context_lengths": DEFAULT_CONTEXT_LENGTHS,
                "split_mode_check": mode,
                "metrics_check": m,
                "torch_pair_feature_rc_max_diff": torch_rc_diff,
            },
            indent=2,
        )
    )


# ---------------------------------------------------------------------------
# CLI & Main Pipeline
# ---------------------------------------------------------------------------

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


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Supervised linear-probe Long-Range VEP benchmark across 1k-32k bp on official LRB splits."
    )
    parser.add_argument("--name", default="run", help="Run identifier -> experiments/logs/eval_<name>_vep_probe.json")
    parser.add_argument("--ckpt", default=None, help="Local path to DeltaKmer .pt checkpoint")
    parser.add_argument("--hf-remote-file", default=None, help="Remote path inside private HF checkpoint repo")
    parser.add_argument("--hf-repo", default="your-hf-account/chromis-checkpoints", help="Private HF checkpoint repo")
    parser.add_argument(
        "--hf-baseline",
        default=None,
        help="Optional published HF DNA baseline (ntv2_50m, dnabert2_117m, hyenadna_32k, caduceus_ps_131k, or repo ID)",
    )
    parser.add_argument("--no-hf-trust-remote-code", dest="hf_trust_remote_code", action="store_false", default=True)
    parser.add_argument("--config", default=None, help="Fallback YAML config if checkpoint omits model_cfg")
    parser.add_argument("--variant", default=None, help="Optional DeltaKmer variant override")

    parser.add_argument("--tasks", default=",".join(DEFAULT_VEP_TASKS), help="Comma-separated LRB VEP tasks")
    parser.add_argument("--lengths", default=",".join(str(x) for x in DEFAULT_CONTEXT_LENGTHS), help="Context lengths (bp)")
    parser.add_argument("--grch38-dir", default="/content/data/grch38", help="Prepared GRCh38 dir (manifest.json + .bin)")
    parser.add_argument("--fasta", default=None, help="Optional GRCh38 FASTA(.gz) path")
    parser.add_argument("--cache-dir", default="/tmp/deltakmer_lrb_cache", help="Cache dir for CSVs/chroms/ckpts")
    parser.add_argument("--strict-ref", action="store_true", help="Drop variants where FASTA center base != CSV REF")

    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation fraction carved from LRB train split")
    parser.add_argument("--val-split-mode", choices=["chrom", "stratified"], default="chrom", help="Train/val split strategy")
    parser.add_argument("--max-train-samples", type=int, default=4000, help="Max train variants per task (after split)")
    parser.add_argument("--max-val-samples", type=int, default=1000, help="Max val variants per task (after split)")
    parser.add_argument("--max-test-samples", type=int, default=1500, help="Max test variants per task (ClinVar total=1018)")

    parser.add_argument(
        "--feature-repr",
        choices=["locus_pool", "locus", "pool"],
        default="locus_pool",
        help="Pair representation built from [h_ref, h_alt, h_alt-h_ref, h_alt*h_ref]",
    )
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated linear probe seeds")
    parser.add_argument("--probe-epochs", type=int, default=40, help="Linear probe epochs")
    parser.add_argument("--probe-batch-size", type=int, default=128, help="Linear probe batch size")
    parser.add_argument("--probe-lr", type=float, default=1e-3, help="Linear probe learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="Linear probe weight decay")
    parser.add_argument("--max-tokens-per-batch", type=int, default=32768, help="Max tokens per extraction microbatch")
    parser.add_argument("--no-rc-check", action="store_true", help="Skip empirical RC-flip test check")

    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="Compute precision on CUDA")
    parser.add_argument("--no-fla", action="store_true", help="Disable flash-linear-attention Triton kernel")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable backbone gradient checkpointing flag")
    parser.add_argument("--out-json", default=None, help="Output path (default: experiments/logs/eval_<name>_vep_probe.json)")
    parser.add_argument("--dry-run", action="store_true", help="Run pure-Python verification checks and exit")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run_checks()
        return

    import torch

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    lengths = sorted({int(x.strip()) for x in args.lengths.split(",") if x.strip()})
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    max_len = max(lengths)

    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out_json) if args.out_json else (REPO_ROOT / "experiments" / "logs" / f"eval_{args.name}_vep_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype == "auto":
        if device.type == "cuda":
            if _native_bf16_supported():
                use_amp, amp_dtype, eff_dtype = True, torch.bfloat16, "bf16"
            else:
                use_amp, amp_dtype, eff_dtype = True, torch.float16, "fp16"
        else:
            use_amp, amp_dtype, eff_dtype = False, torch.float32, "fp32"
    elif args.dtype == "bf16":
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32
        eff_dtype = "bf16" if use_amp else "fp32"
    elif args.dtype == "fp16":
        use_amp = device.type == "cuda"
        amp_dtype = torch.float16 if use_amp else torch.float32
        eff_dtype = "fp16" if use_amp else "fp32"
    else:
        use_amp, amp_dtype, eff_dtype = False, torch.float32, "fp32"

    model_info: dict[str, Any]
    backbone = None
    hf_encoder = None
    hf_tok = None
    hf_max_tokens: int | None = None

    if args.hf_baseline:
        repo_id = resolve_hf_baseline_id(args.hf_baseline)
        print(f"[vep_probe] Loading HF baseline '{repo_id}' (device={device}, dtype={eff_dtype})...", flush=True)
        hf_encoder, hf_tok = _load_hf_encoder_and_tok(repo_id, args.hf_trust_remote_code)
        hf_encoder = hf_encoder.to(device).eval()
        hf_max_tokens = _hf_resolve_max_tokens(hf_tok, getattr(hf_encoder, "config", None))
        model_info = {
            "source": "hf_baseline",
            "repo_id": repo_id,
            "rcps": bool(getattr(getattr(hf_encoder, "config", None), "rcps", False)),
            "max_model_tokens": hf_max_tokens,
        }
    else:
        ckpt_path = resolve_checkpoint_path(args.ckpt, args.hf_remote_file, args.hf_repo, cache_dir)
        backbone = _load_deltakmer_backbone(
            ckpt_path,
            args.config,
            args.variant,
            max_seq_len=max_len,
            prefer_fla=not args.no_fla,
            grad_checkpoint=args.grad_checkpoint,
        ).to(device).eval()
        model_info = {
            "source": "deltakmer_ckpt",
            "ckpt_path": str(ckpt_path) if ckpt_path else None,
            "hf_remote_file": args.hf_remote_file,
            "variant": backbone.cfg.variant,
            "d_model": backbone.cfg.d_model,
            "n_layers": backbone.cfg.n_layers,
            "use_rc_ple": backbone.cfg.use_rc_ple,
            "param_counts": backbone.count_parameters(),
        }

    grch38_dir = Path(args.grch38_dir) if args.grch38_dir else None
    fasta_path = Path(args.fasta) if args.fasta else None
    reader = GRCh38WindowReader(cache_dir=cache_dir, grch38_dir=grch38_dir, fasta_path=fasta_path)

    report: dict[str, Any] = {
        "name": args.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": eff_dtype,
        "feature_repr": args.feature_repr,
        "seeds": seeds,
        "context_lengths": lengths,
        "model": model_info,
        "tasks": {},
    }

    try:
        for tname in tasks:
            t_start = time.time()
            print(f"[vep_probe] Preparing LRB task '{tname}'...", flush=True)
            csv_path = fetch_lrb_task_csv(tname, cache_dir)
            raw_train, raw_test = parse_lrb_csv_records(tname, csv_path)
            tr_pool, va_pool, val_split_mode = split_train_val_records(
                raw_train, val_ratio=args.val_ratio, seed=seeds[0], mode=args.val_split_mode
            )
            assert_disjoint_splits(tr_pool, va_pool, raw_test)

            tr_sub = _stratified_subsample(tr_pool, args.max_train_samples, seed=seeds[0])
            va_sub = _stratified_subsample(va_pool, args.max_val_samples, seed=seeds[0] + 1)
            te_sub = _stratified_subsample(raw_test, args.max_test_samples, seed=seeds[0] + 2)
            assert_disjoint_splits(tr_sub, va_sub, te_sub)

            tr_recs, tr_ref_chk = attach_max_context_sequences(tr_sub, reader, max_len, strict_ref=args.strict_ref)
            va_recs, va_ref_chk = attach_max_context_sequences(va_sub, reader, max_len, strict_ref=args.strict_ref)
            te_recs, te_ref_chk = attach_max_context_sequences(te_sub, reader, max_len, strict_ref=args.strict_ref)

            y_tr = [int(r["label"]) for r in tr_recs]
            y_va = [int(r["label"]) for r in va_recs]
            y_te = [int(r["label"]) for r in te_recs]
            te_dist_tss = [r.get("dist_tss") for r in te_recs]

            by_length: dict[str, Any] = {}
            for ctx_len in lengths:
                c_t0 = time.time()
                tr_pairs = [slice_variant_window(r["ref_seq"], r["alt_seq"], ctx_len) for r in tr_recs]
                va_pairs = [slice_variant_window(r["ref_seq"], r["alt_seq"], ctx_len) for r in va_recs]
                te_pairs = [slice_variant_window(r["ref_seq"], r["alt_seq"], ctx_len) for r in te_recs]
                te_rc_pairs = [
                    (reverse_complement_str(r), reverse_complement_str(a)) for r, a in te_pairs
                ]

                try:
                    def _extract(pairs_in: Sequence[tuple[str, str]]) -> Any:
                        if backbone is not None:
                            return extract_deltakmer_pair_features(
                                backbone,
                                pairs_in,
                                ctx_len,
                                args.max_tokens_per_batch,
                                device,
                                use_amp,
                                amp_dtype,
                                feature_repr=args.feature_repr,
                            )
                        return extract_hf_pair_features(
                            hf_encoder,
                            hf_tok,
                            pairs_in,
                            ctx_len,
                            args.max_tokens_per_batch,
                            hf_max_tokens,
                            device,
                            use_amp,
                            amp_dtype,
                            feature_repr=args.feature_repr,
                        )

                    x_tr = _extract(tr_pairs)
                    x_va = _extract(va_pairs)
                    x_te = _extract(te_pairs)
                    x_te_rc = None if args.no_rc_check else _extract(te_rc_pairs)

                    runs = []
                    for seed in seeds:
                        runs.append(
                            run_vep_linear_probe_seed(
                                x_train=x_tr,
                                y_train=y_tr,
                                x_val=x_va,
                                y_val=y_va,
                                x_test=x_te,
                                y_test=y_te,
                                seed=seed,
                                device=device,
                                epochs=args.probe_epochs,
                                batch_size=args.probe_batch_size,
                                lr=args.probe_lr,
                                weight_decay=args.weight_decay,
                                x_test_rc=x_te_rc,
                                test_dist_tss=te_dist_tss,
                            )
                        )
                    summary = summarize_seed_metrics([r["test_metrics"] for r in runs])

                    tss_summary: dict[str, Any] = {}
                    bin_names = sorted({b for r in runs for b in r.get("tss_bins", {}).keys()})
                    for bname in bin_names:
                        vals = [r["tss_bins"][bname]["auroc"] for r in runs if bname in r.get("tss_bins", {}) and r["tss_bins"][bname]["auroc"] is not None]
                        n_bin = next((r["tss_bins"][bname]["n"] for r in runs if bname in r.get("tss_bins", {})), 0)
                        if vals:
                            tss_summary[bname] = {
                                "n": n_bin,
                                "auroc_mean": round(sum(vals) / len(vals), 6),
                            }

                    by_length[str(ctx_len)] = {
                        "oom": False,
                        "exceeds_max_len": False,
                        "feature_dim": int(x_tr.shape[1]),
                        "n_train": len(tr_recs),
                        "n_val": len(va_recs),
                        "n_test": len(te_recs),
                        "runs": runs,
                        "summary": summary,
                        "tss_bin_summary": tss_summary,
                        "elapsed_sec": round(time.time() - c_t0, 2),
                    }
                    print(
                        f"[vep_probe] {tname} L={ctx_len}: auroc={summary.get('auroc', {}).get('mean')} "
                        f"auprc={summary.get('auprc', {}).get('mean')} "
                        f"rc_flip={summary.get('rc_flip_rate', {}).get('mean')} ({by_length[str(ctx_len)]['elapsed_sec']}s)",
                        flush=True,
                    )
                except _ContextLimitExceeded as exc:
                    by_length[str(ctx_len)] = {
                        "oom": True,
                        "exceeds_max_len": True,
                        "error": str(exc),
                        "elapsed_sec": round(time.time() - c_t0, 2),
                    }
                    print(f"[vep_probe] {tname} L={ctx_len}: exceeds_max_len ({exc})", flush=True)
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    gc.collect()
                    by_length[str(ctx_len)] = {
                        "oom": True,
                        "exceeds_max_len": False,
                        "error": str(exc),
                        "elapsed_sec": round(time.time() - c_t0, 2),
                    }
                    print(f"[vep_probe] {tname} L={ctx_len}: CUDA OOM", flush=True)

            # Context scaling summary across lengths
            auroc_by_len = {
                k: v["summary"]["auroc"]["mean"]
                for k, v in by_length.items()
                if not v.get("oom") and "auroc" in v.get("summary", {})
            }
            scaling: dict[str, Any] = {"auroc_by_length": auroc_by_len}
            if "1024" in auroc_by_len and "32768" in auroc_by_len:
                scaling["delta_32k_vs_1k_auroc"] = round(auroc_by_len["32768"] - auroc_by_len["1024"], 6)
            if "1024" in auroc_by_len and "16384" in auroc_by_len:
                scaling["delta_16k_vs_1k_auroc"] = round(auroc_by_len["16384"] - auroc_by_len["1024"], 6)
            if "4096" in auroc_by_len and "32768" in auroc_by_len:
                scaling["delta_32k_vs_4k_auroc"] = round(auroc_by_len["32768"] - auroc_by_len["4096"], 6)

            report["tasks"][tname] = {
                "val_split_mode": val_split_mode,
                "splits": {
                    "n_train": len(tr_recs),
                    "n_val": len(va_recs),
                    "n_test": len(te_recs),
                    "train_chroms": sorted({r["chrom"] for r in tr_recs}),
                    "val_chroms": sorted({r["chrom"] for r in va_recs}),
                    "test_chroms": sorted({r["chrom"] for r in te_recs}),
                    "ref_base_checks": {"train": tr_ref_chk, "val": va_ref_chk, "test": te_ref_chk},
                },
                "by_length": by_length,
                "context_scaling": scaling,
                "elapsed_sec": round(time.time() - t_start, 2),
            }
            out_path.write_text(json.dumps(_sanitize_json(report), indent=2), encoding="utf-8")
    finally:
        reader.close()

    out_path.write_text(json.dumps(_sanitize_json(report), indent=2), encoding="utf-8")
    print(f"[vep_probe] Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
