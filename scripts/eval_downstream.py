#!/usr/bin/env python3
"""Downstream evaluation harness for DeltaKmer DNA Foundation Models.

Supports:
  - Nucleotide Transformer downstream benchmark (`--suite nt18` or fast pilot `--suite nt3`)
    from `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`.
  - Genomic Benchmarks (`--suite gb8`, all 8 tasks) via HuggingFace
    `katarinagresova/Genomic_Benchmarks_<task>` with fallback to `genomic_benchmarks`.
  - Long-Range Variant Effect Prediction (`--suite vep`): zero-shot masked log-likelihood
    ratio `log P(alt|ctx) - log P(ref|ctx)` across context lengths [1024, 4096, 16384, 32768]
    using `InstaDeepAI/genomics-long-range-benchmark` (ClinVar pathogenic & causal eQTL)
    or local ClinVar GRCh38 VCF + FASTA.
  - Checkpoint loading from local path or private HF Hub repo (`your-hf-account/chromis-checkpoints`)
    via `scripts/hf_sync.py`.
  - Multi-seed linear probe and/or full fine-tuning with strict train/val/test separation
    (zero test leakage), computing exact MCC, macro-F1, accuracy, AUROC, and AUPRC.
  - Pure-Python `--dry-run` mode for local CPU verification without PyTorch/GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from deltakmer.tokenizer import (  # noqa: E402
    A_ID,
    BASE_TO_ID,
    C_ID,
    G_ID,
    MASK_ID,
    N_ID,
    PAD_ID,
    T_ID,
    DNATokenizer,
    reverse_complement_str,
)

# ---------------------------------------------------------------------------
# Benchmark Task Definitions
# ---------------------------------------------------------------------------

NT18_TASKS: list[str] = [
    "H2AFZ",
    "H3K27ac",
    "H3K27me3",
    "H3K36me3",
    "H3K4me1",
    "H3K4me2",
    "H3K4me3",
    "H3K9ac",
    "H3K9me3",
    "H4K20me1",
    "enhancers",
    "enhancers_types",
    "promoter_all",
    "promoter_no_tata",
    "promoter_tata",
    "splice_sites_acceptor",
    "splice_sites_all",
    "splice_sites_donor",
]

NT3_TASKS: list[str] = [
    "promoter_all",
    "enhancers",
    "splice_sites_all",
]

# Handle singular/plural naming drift across dataset snapshots cleanly.
NT_TASK_ALIASES: dict[str, list[str]] = {
    "splice_sites_acceptor": ["splice_sites_acceptor", "splice_sites_acceptors"],
    "splice_sites_donor": ["splice_sites_donor", "splice_sites_donors"],
}

GB8_TASKS: list[str] = [
    "demo_coding_vs_intergenomic_seqs",
    "demo_human_or_worm",
    "drosophila_enhancers_stark",
    "human_enhancers_cohn",
    "human_enhancers_ensembl",
    "human_ensembl_regulatory",
    "human_nontata_promoters",
    "human_ocr_ensembl",
]

VEP_DEFAULT_TASKS: list[str] = [
    "variant_effect_pathogenic_clinvar",
    "variant_effect_causal_eqtl",
]

VEP_DEFAULT_LENGTHS: list[int] = [1024, 4096, 16384, 32768]

CANONICAL_BASE_IDS: tuple[int, int, int, int] = (A_ID, C_ID, G_ID, T_ID)

# Published SOTA DNA Foundation Model HuggingFace baseline aliases (--hf-baseline)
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


def resolve_hf_baseline_id(name_or_repo: str) -> str:
    """Resolve short SOTA alias (e.g., `nt-v2-50m`, `dnabert2`) to full HF repo ID."""
    key = name_or_repo.strip()
    return HF_BASELINE_ALIASES.get(key.lower(), key)


def find_differing_token_spans(
    ref_ids: Sequence[int],
    alt_ids: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Find minimal differing token index spans `(ref_span, alt_span)` between two token sequences.

    Handles both equal-length single-nucleotide tokenizers (Caduceus/HyenaDNA) and
    variable-length multi-base/BPE tokenizers (NT-v2 6-mer, DNABERT-2 BPE).
    """
    n_ref = len(ref_ids)
    n_alt = len(alt_ids)
    prefix = 0
    limit = min(n_ref, n_alt)
    while prefix < limit and int(ref_ids[prefix]) == int(alt_ids[prefix]):
        prefix += 1
    suffix = 0
    while (
        suffix < (limit - prefix)
        and int(ref_ids[n_ref - 1 - suffix]) == int(alt_ids[n_alt - 1 - suffix])
    ):
        suffix += 1
    ref_span = list(range(prefix, n_ref - suffix))
    alt_span = list(range(prefix, n_alt - suffix))
    return ref_span, alt_span


# ---------------------------------------------------------------------------
# Pure-Python Exact Metrics (verified against scikit-learn formulas)
# ---------------------------------------------------------------------------

def compute_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if int(t) == int(p))
    return correct / n


def compute_mcc(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Exact Gorodkin multiclass/binary Matthews Correlation Coefficient (R_K).

    Matches `sklearn.metrics.matthews_corrcoef` identically for both binary and
    multiclass predictions. Returns 0.0 when denominator is zero.
    """
    n = len(y_true)
    if n == 0:
        return 0.0
    classes = sorted({int(v) for v in y_true} | {int(v) for v in y_pred})
    idx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    conf = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        conf[idx[int(t)]][idx[int(p)]] += 1

    c_diag = sum(conf[i][i] for i in range(k))
    s = float(n)
    t_sum = [sum(conf[i][j] for j in range(k)) for i in range(k)]
    p_sum = [sum(conf[i][j] for i in range(k)) for j in range(k)]

    num = c_diag * s - sum(p_sum[i] * t_sum[i] for i in range(k))
    denom_p = s * s - sum(v * v for v in p_sum)
    denom_t = s * s - sum(v * v for v in t_sum)
    denom = math.sqrt(max(0.0, denom_p) * max(0.0, denom_t))
    if denom <= 0.0:
        return 0.0
    return num / denom


def compute_macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Exact macro-averaged F1 across classes present in y_true (zero_division=0)."""
    if not y_true:
        return 0.0
    classes = sorted({int(v) for v in y_true})
    f1s: list[float] = []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if int(t) == c and int(p) == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if int(t) != c and int(p) == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if int(t) == c and int(p) != c)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s)


def compute_binary_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact binary ROC-AUC via Mann-Whitney U rank-sum with tie averaging."""
    n = len(y_true)
    if n == 0:
        return float("nan")
    n_pos = sum(1 for y in y_true if int(y) == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = sorted(range(n), key=lambda i: float(y_score[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        val = float(y_score[order[i]])
        while j < n and float(y_score[order[j]]) == val:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-based average rank for ties
        for m in range(i, j):
            ranks[order[m]] = avg_rank
        i = j

    sum_pos_ranks = sum(ranks[k] for k in range(n) if int(y_true[k]) == 1)
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return u_stat / (n_pos * n_neg)


def compute_binary_auprc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact Average Precision (matches `sklearn.metrics.average_precision_score`)."""
    n = len(y_true)
    n_pos = sum(1 for y in y_true if int(y) == 1)
    if n == 0 or n_pos == 0:
        return float("nan")

    # Sort descending by score; group identical scores cleanly.
    pairs = sorted(zip(y_score, y_true), key=lambda x: float(x[0]), reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < n:
        score = float(pairs[i][0])
        j = i
        while j < n and float(pairs[j][0]) == score:
            if int(pairs[j][1]) == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def compute_multiclass_auroc(
    y_true: Sequence[int],
    y_probs: Sequence[Sequence[float]],
) -> float:
    """Binary AUROC (if 2 classes) or macro One-vs-Rest AUROC (if >=3 classes)."""
    if not y_true or not y_probs:
        return float("nan")
    n_classes = len(y_probs[0])
    if n_classes == 2:
        return compute_binary_auroc(y_true, [row[1] for row in y_probs])
    aucs: list[float] = []
    for c in range(n_classes):
        y_bin = [1 if int(y) == c else 0 for y in y_true]
        auc = compute_binary_auroc(y_bin, [row[c] for row in y_probs])
        if not math.isnan(auc):
            aucs.append(auc)
    return (sum(aucs) / len(aucs)) if aucs else float("nan")


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_probs: Sequence[Sequence[float]] | None = None,
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "mcc": round(compute_mcc(y_true, y_pred), 6),
        "macro_f1": round(compute_macro_f1(y_true, y_pred), 6),
        "accuracy": round(compute_accuracy(y_true, y_pred), 6),
    }
    if y_probs is not None:
        auroc = compute_multiclass_auroc(y_true, y_probs)
        metrics["auroc"] = round(auroc, 6) if not math.isnan(auroc) else float("nan")
        if len(y_probs[0]) == 2:
            auprc = compute_binary_auprc(y_true, [row[1] for row in y_probs])
            metrics["auprc"] = round(auprc, 6) if not math.isnan(auprc) else float("nan")
    return metrics


def compute_rc_consistency(
    preds_fwd: Sequence[int],
    preds_rc: Sequence[int],
    probs_fwd: Sequence[Sequence[float]] | None = None,
    probs_rc: Sequence[Sequence[float]] | None = None,
) -> dict[str, float]:
    """Measure empirical reverse-complement prediction consistency on test sequences.

    Returns:
      - `rc_flip_rate`: fraction of test items where argmax(f(x)) != argmax(f(RC(x)))
      - `rc_flip_count`: integer count of flipped predictions
      - `rc_prob_max_abs_diff`: max |P(x) - P(RC(x))| over all items & classes
      - `rc_prob_mean_abs_diff`: mean |P(x) - P(RC(x))| over all items & classes
    """
    n = len(preds_fwd)
    if n == 0 or len(preds_rc) != n:
        return {
            "rc_flip_rate": 0.0,
            "rc_flip_count": 0,
            "rc_prob_max_abs_diff": 0.0,
            "rc_prob_mean_abs_diff": 0.0,
        }
    flips = sum(1 for a, b in zip(preds_fwd, preds_rc) if int(a) != int(b))
    max_diff = 0.0
    sum_diff = 0.0
    n_entries = 0
    if probs_fwd is not None and probs_rc is not None and len(probs_fwd) == len(probs_rc):
        for pf, pr in zip(probs_fwd, probs_rc):
            for a, b in zip(pf, pr):
                d = abs(float(a) - float(b))
                if d > max_diff:
                    max_diff = d
                sum_diff += d
                n_entries += 1
    return {
        "rc_flip_rate": round(flips / n, 6),
        "rc_flip_count": flips,
        "rc_prob_max_abs_diff": round(max_diff, 8),
        "rc_prob_mean_abs_diff": round(sum_diff / max(1, n_entries), 8),
    }


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired bootstrap confidence interval and hypothesis test for H1: mean(A) != mean(B).

    Uses percentile 95% CI on paired differences `d_i = a_i - b_i`, plus centered-null
    two-sided bootstrap p-value and one-sided P_boot(mean(d*) <= 0).
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(f"Mismatched lengths: {len(scores_a)} vs {len(scores_b)}")
    n = len(scores_a)
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_two_sided": 1.0, "p_one_sided_gt": 1.0}

    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    obs_mean = sum(diffs) / n
    sorted_d = sorted(diffs)
    obs_median = sorted_d[n // 2] if n % 2 == 1 else 0.5 * (sorted_d[n // 2 - 1] + sorted_d[n // 2])
    n_wins = sum(1 for d in diffs if d > 1e-12)
    n_losses = sum(1 for d in diffs if d < -1e-12)
    n_ties = n - n_wins - n_losses

    rng = random.Random(seed)
    boot_means: list[float] = []
    null_extreme = 0
    le_zero = 0
    centered = [d - obs_mean for d in diffs]

    for _ in range(n_boot):
        s_diff = 0.0
        s_null = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            s_diff += diffs[idx]
            s_null += centered[idx]
        m_diff = s_diff / n
        m_null = s_null / n
        boot_means.append(m_diff)
        if abs(m_null) >= abs(obs_mean) - 1e-12:
            null_extreme += 1
        if m_diff <= 0.0:
            le_zero += 1

    boot_means.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))

    return {
        "n": n,
        "mean_a": round(sum(float(x) for x in scores_a) / n, 6),
        "mean_b": round(sum(float(x) for x in scores_b) / n, 6),
        "mean_diff": round(obs_mean, 6),
        "median_diff": round(obs_median, 6),
        "n_wins": n_wins,
        "n_ties": n_ties,
        "n_losses": n_losses,
        "ci95_low": round(boot_means[lo_idx], 6),
        "ci95_high": round(boot_means[hi_idx], 6),
        "p_two_sided": round((null_extreme + 1) / (n_boot + 1), 6),
        "p_one_sided_gt": round((le_zero + 1) / (n_boot + 1), 6),
        "n_boot": n_boot,
    }


def _wilcoxon_exact_dp_tail(n: int, w_obs: int) -> float:
    """Exact P(W+ <= w_obs) under H0 for n untied non-zero differences via O(n^3) DP."""
    max_s = n * (n + 1) // 2
    dp = [0] * (max_s + 1)
    dp[0] = 1
    cur_max = 0
    for r in range(1, n + 1):
        for s in range(cur_max, -1, -1):
            dp[s + r] += dp[s]
        cur_max += r
    total = 1 << n
    tail_count = sum(dp[: min(w_obs, max_s) + 1])
    return tail_count / total


def wilcoxon_signed_rank_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test (exact DP for untied n<=25; tie-corrected normal otherwise)."""
    if len(scores_a) != len(scores_b):
        raise ValueError(f"Mismatched lengths: {len(scores_a)} vs {len(scores_b)}")
    nz_diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b) if abs(float(a) - float(b)) > 1e-12]
    n = len(nz_diffs)
    if n == 0:
        return {
            "n_nonzero": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "method": "degenerate",
            "p_two_sided": 1.0,
            "p_one_sided_gt": 0.5,
        }

    abs_indexed = sorted(enumerate(nz_diffs), key=lambda x: abs(x[1]))
    ranks = [0.0] * n
    has_ties = False
    tie_term = 0.0
    i = 0
    while i < n:
        j = i + 1
        v = abs(abs_indexed[i][1])
        while j < n and abs(abs(abs_indexed[j][1]) - v) <= 1e-12:
            j += 1
        t = j - i
        if t > 1:
            has_ties = True
            tie_term += t * (t * t - 1)
        avg_r = 0.5 * (i + 1 + j)
        for m in range(i, j):
            ranks[abs_indexed[m][0]] = avg_r
        i = j

    w_plus = sum(ranks[k] for k in range(n) if nz_diffs[k] > 0)
    w_minus = sum(ranks[k] for k in range(n) if nz_diffs[k] < 0)
    w_min = min(w_plus, w_minus)

    if not has_ties and n <= 25:
        p_one_gt = _wilcoxon_exact_dp_tail(n, int(round(w_minus)))
        p_two = min(1.0, 2.0 * _wilcoxon_exact_dp_tail(n, int(round(w_min))))
        return {
            "n_nonzero": n,
            "w_plus": round(w_plus, 4),
            "w_minus": round(w_minus, 4),
            "method": "exact_dp",
            "p_two_sided": round(p_two, 8),
            "p_one_sided_gt": round(p_one_gt, 8),
        }

    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_term) / 24.0
    if var <= 0.0:
        return {
            "n_nonzero": n,
            "w_plus": round(w_plus, 4),
            "w_minus": round(w_minus, 4),
            "method": "normal_approx",
            "p_two_sided": 1.0,
            "p_one_sided_gt": 0.5,
        }
    sd = math.sqrt(var)
    # Continuity-corrected z
    z_two = (abs(w_plus - mu) - 0.5) / sd
    z_gt = ((w_plus - mu) - 0.5) / sd
    p_two = min(1.0, max(0.0, math.erfc(max(0.0, z_two) / math.sqrt(2.0))))
    p_one_gt = min(1.0, max(0.0, 0.5 * math.erfc(z_gt / math.sqrt(2.0))))
    return {
        "n_nonzero": n,
        "w_plus": round(w_plus, 4),
        "w_minus": round(w_minus, 4),
        "z_score": round(z_gt, 5),
        "method": "normal_approx",
        "p_two_sided": round(p_two, 8),
        "p_one_sided_gt": round(p_one_gt, 8),
    }


def compare_eval_reports(
    cand_report: dict[str, Any],
    base_report: dict[str, Any],
    suite: str = "nt18",
    mode: str = "finetune",
    metric: str = "mcc",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two eval_<name>.json reports with paired bootstrap CI & Wilcoxon tests."""
    cand_tasks = cand_report.get("suites", {}).get(suite, {}).get("tasks", {})
    base_tasks = base_report.get("suites", {}).get(suite, {}).get("tasks", {})
    common_tasks = sorted(set(cand_tasks.keys()) & set(base_tasks.keys()))

    task_names: list[str] = []
    cand_means: list[float] = []
    base_means: list[float] = []
    per_task: dict[str, Any] = {}

    for t in common_tasks:
        cm = cand_tasks[t].get(mode, {}).get("summary", {}).get(metric, {})
        bm = base_tasks[t].get(mode, {}).get("summary", {}).get(metric, {})
        if "mean" not in cm or "mean" not in bm:
            continue
        c_val = float(cm["mean"])
        b_val = float(bm["mean"])
        task_names.append(t)
        cand_means.append(c_val)
        base_means.append(b_val)

        # Also extract paired per-seed deltas if both runs share identical seeds
        c_runs = {r["seed"]: r["test_metrics"].get(metric) for r in cand_tasks[t].get(mode, {}).get("runs", []) if metric in r.get("test_metrics", {})}
        b_runs = {r["seed"]: r["test_metrics"].get(metric) for r in base_tasks[t].get(mode, {}).get("runs", []) if metric in r.get("test_metrics", {})}
        shared_seeds = sorted(set(c_runs.keys()) & set(b_runs.keys()))
        t_rec: dict[str, Any] = {
            "candidate_mean": round(c_val, 6),
            "baseline_mean": round(b_val, 6),
            "delta": round(c_val - b_val, 6),
            "n_shared_seeds": len(shared_seeds),
        }
        if len(shared_seeds) >= 2:
            sa = [float(c_runs[s]) for s in shared_seeds]
            sb = [float(b_runs[s]) for s in shared_seeds]
            t_rec["seed_bootstrap"] = paired_bootstrap_test(sa, sb, n_boot=min(2000, n_boot), seed=seed)
        per_task[t] = t_rec

    return {
        "candidate": cand_report.get("name"),
        "baseline": base_report.get("name"),
        "suite": suite,
        "mode": mode,
        "metric": metric,
        "n_common_tasks": len(task_names),
        "tasks": task_names,
        "paired_bootstrap": paired_bootstrap_test(cand_means, base_means, n_boot=n_boot, seed=seed),
        "wilcoxon_signed_rank": wilcoxon_signed_rank_test(cand_means, base_means),
        "per_task": per_task,
    }


def summarize_seed_metrics(seed_results: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate list of per-seed metric dicts into mean/std/min/max and 95% CI."""
    if not seed_results:
        return {}
    # Exact two-sided Student-t 97.5th percentile for small df (n_seeds = 2..10), else 1.96
    t_crit_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    keys = sorted({k for r in seed_results for k in r.keys()})
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in seed_results if k in r and not math.isnan(float(r[k]))]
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
# Pure-Python Stratified Split & Sequence Helpers (Zero Test Leakage)
# ---------------------------------------------------------------------------

def stratified_train_val_split(
    sequences: Sequence[str],
    labels: Sequence[int],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[str], list[int], list[str], list[int]]:
    """Deterministic stratified train/val split with zero index overlap."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(int(lbl), []).append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for cls in sorted(by_class.keys()):
        idxs = list(by_class[cls])
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_ratio))) if len(idxs) > 1 else 0
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return (
        [sequences[i] for i in train_idx],
        [int(labels[i]) for i in train_idx],
        [sequences[i] for i in val_idx],
        [int(labels[i]) for i in val_idx],
    )


def center_crop_variant_pair(
    ref_seq: str,
    alt_seq: str,
    context_len: int,
) -> tuple[str, str, list[int]]:
    """Center-crop (or N-pad) a (ref, alt) sequence pair around variant site(s).

    Returns `(ref_win, alt_win, diff_positions)` where `diff_positions` are the
    indices within the returned window where `ref_win[i] != alt_win[i]`.
    """
    ref_u = ref_seq.upper()
    alt_u = alt_seq.upper()
    n = min(len(ref_u), len(alt_u))
    ref_u = ref_u[:n]
    alt_u = alt_u[:n]

    diffs = [i for i in range(n) if ref_u[i] != alt_u[i]]
    center = diffs[len(diffs) // 2] if diffs else (n // 2)

    half = context_len // 2
    start = center - half
    end = start + context_len

    pad_left = max(0, -start)
    pad_right = max(0, end - n)
    slice_start = max(0, start)
    slice_end = min(n, end)

    ref_win = ("N" * pad_left) + ref_u[slice_start:slice_end] + ("N" * pad_right)
    alt_win = ("N" * pad_left) + alt_u[slice_start:slice_end] + ("N" * pad_right)

    new_diffs = [i for i in range(len(ref_win)) if ref_win[i] != alt_win[i]]
    return ref_win, alt_win, new_diffs


# ---------------------------------------------------------------------------
# Checkpoint Resolution (Local or Private HF Hub via scripts/hf_sync.py)
# ---------------------------------------------------------------------------

def resolve_checkpoint_path(
    ckpt: str | None,
    hf_remote_file: str | None,
    hf_repo: str,
    cache_dir: str,
) -> Path | None:
    """Return local path to checkpoint, downloading from private HF Hub if requested."""
    if ckpt:
        p = Path(ckpt)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    if hf_remote_file:
        dst_dir = Path(cache_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        local_target = dst_dir / hf_remote_file
        if local_target.exists():
            print(f"[eval] Using cached HF checkpoint: {local_target}")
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
        print(f"[eval] Downloading {hf_repo}/{hf_remote_file} via hf_sync.py...")
        subprocess.run(cmd, check=True)
        if not local_target.exists():
            candidates = list(dst_dir.rglob(Path(hf_remote_file).name))
            if candidates:
                return candidates[0]
            raise FileNotFoundError(f"Downloaded checkpoint not found under {dst_dir}")
        return local_target

    return None


def load_deltakmer_config_from_ckpt(
    ckpt_obj: dict[str, Any],
    fallback_yaml: str | None = None,
    variant_override: str | None = None,
    min_max_seq_len: int | None = None,
) -> Any:
    """Reconstruct DeltaKmerConfig safely from checkpoint metadata or YAML fallback."""
    from deltakmer.config import DeltaKmerConfig, load_yaml_config

    valid_fields = {f.name for f in dataclasses.fields(DeltaKmerConfig)}
    if "model_cfg" in ckpt_obj and isinstance(ckpt_obj["model_cfg"], dict):
        filtered = {k: v for k, v in ckpt_obj["model_cfg"].items() if k in valid_fields}
        cfg = DeltaKmerConfig(**filtered)
    elif fallback_yaml:
        _, _, cfg, _ = load_yaml_config(fallback_yaml)
    else:
        raise ValueError("Checkpoint lacks `model_cfg` and no `--config` fallback was provided.")

    if variant_override:
        cfg.variant = variant_override
        cfg.__post_init__()
    if min_max_seq_len is not None and cfg.max_seq_len < min_max_seq_len:
        cfg.max_seq_len = min_max_seq_len
    return cfg


def extract_backbone_state_dict(raw_sd: dict[str, Any]) -> dict[str, Any]:
    """Strip `backbone.` prefix from DeltaKmerForMaskedLM state_dict if present."""
    if any(k.startswith("backbone.") for k in raw_sd.keys()):
        return {
            k[len("backbone."):]: v
            for k, v in raw_sd.items()
            if k.startswith("backbone.")
        }
    return dict(raw_sd)


# ---------------------------------------------------------------------------
# Dataset Loaders (NT-18 / NT-3, GB-8, Long-Range VEP / ClinVar)
# ---------------------------------------------------------------------------

_NT_DATASET_CACHE: Any = None


def load_nt_task_splits(
    task_name: str,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    seed: int = 42,
) -> tuple[list[str], list[int], list[str], list[int]]:
    """Load official train & test splits for one NT revised task from HuggingFace."""
    global _NT_DATASET_CACHE
    from datasets import load_dataset

    if _NT_DATASET_CACHE is None:
        _NT_DATASET_CACHE = load_dataset("InstaDeepAI/nucleotide_transformer_downstream_tasks_revised")
    ds = _NT_DATASET_CACHE
    accepted = set(NT_TASK_ALIASES.get(task_name, [task_name]))

    def _extract(split_name: str, limit: int | None) -> tuple[list[str], list[int]]:
        sub = ds[split_name].filter(lambda ex: ex["task"] in accepted)
        seqs = list(sub["sequence"])
        lbls = [int(x) for x in sub["label"]]
        if limit is not None and len(seqs) > limit:
            rng = random.Random(seed)
            idxs = list(range(len(seqs)))
            rng.shuffle(idxs)
            idxs = idxs[:limit]
            seqs = [seqs[i] for i in idxs]
            lbls = [lbls[i] for i in idxs]
        return seqs, lbls

    train_seqs, train_lbls = _extract("train", max_train_samples)
    test_seqs, test_lbls = _extract("test", max_test_samples)
    if not train_seqs or not test_seqs:
        raise ValueError(f"NT task '{task_name}' returned empty split (train={len(train_seqs)}, test={len(test_seqs)}).")
    return train_seqs, train_lbls, test_seqs, test_lbls


def load_gb_task_splits(
    task_name: str,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    seed: int = 42,
) -> tuple[list[str], list[int], list[str], list[int]]:
    """Load official train & test splits for one Genomic Benchmarks task.

    Tries HuggingFace (`katarinagresova/Genomic_Benchmarks_<task>`) first, with
    automatic fallback to the `genomic_benchmarks` Python package.
    """
    train_seqs: list[str] = []
    train_lbls: list[int] = []
    test_seqs: list[str] = []
    test_lbls: list[int] = []

    hf_err: Exception | None = None
    try:
        from datasets import load_dataset

        repo_id = f"katarinagresova/Genomic_Benchmarks_{task_name}"
        ds = load_dataset(repo_id)

        def _read_split(split_ds: Any) -> tuple[list[str], list[int]]:
            cols = set(split_ds.column_names)
            seq_col = "seq" if "seq" in cols else ("sequence" if "sequence" in cols else next(iter(cols)))
            lbl_col = "label" if "label" in cols else "target"
            return list(split_ds[seq_col]), [int(x) for x in split_ds[lbl_col]]

        train_seqs, train_lbls = _read_split(ds["train"])
        test_key = "test" if "test" in ds else ("validation" if "validation" in ds else "train")
        if test_key == "train":
            raise ValueError(f"HF repo {repo_id} has no separate test/validation split.")
        test_seqs, test_lbls = _read_split(ds[test_key])
    except Exception as exc:
        hf_err = exc

    if not train_seqs:
        try:
            from genomic_benchmarks.loc2seq import download_dataset

            ds_dir = Path(download_dataset(task_name, version=0))
            class_dirs = sorted(p.name for p in (ds_dir / "train").iterdir() if p.is_dir())
            class_to_id = {name: i for i, name in enumerate(class_dirs)}

            def _read_dir(split: str) -> tuple[list[str], list[int]]:
                seqs_out: list[str] = []
                lbls_out: list[int] = []
                for cname, cid in class_to_id.items():
                    cpath = ds_dir / split / cname
                    if not cpath.exists():
                        continue
                    for fp in sorted(cpath.glob("*.txt")):
                        seqs_out.append(fp.read_text(encoding="utf-8").strip())
                        lbls_out.append(cid)
                return seqs_out, lbls_out

            train_seqs, train_lbls = _read_dir("train")
            test_seqs, test_lbls = _read_dir("test")
        except Exception as pkg_err:
            raise RuntimeError(
                f"Failed to load Genomic Benchmarks task '{task_name}' via both HF ({hf_err}) "
                f"and genomic_benchmarks package ({pkg_err})."
            ) from pkg_err

    def _cap(seqs: list[str], lbls: list[int], limit: int | None) -> tuple[list[str], list[int]]:
        if limit is None or len(seqs) <= limit:
            return seqs, lbls
        rng = random.Random(seed)
        idxs = list(range(len(seqs)))
        rng.shuffle(idxs)
        idxs = idxs[:limit]
        return [seqs[i] for i in idxs], [lbls[i] for i in idxs]

    train_seqs, train_lbls = _cap(train_seqs, train_lbls, max_train_samples)
    test_seqs, test_lbls = _cap(test_seqs, test_lbls, max_test_samples)
    return train_seqs, train_lbls, test_seqs, test_lbls


def load_vep_hf_variants(
    task_name: str,
    sequence_length: int,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load real SNP variants from `InstaDeepAI/genomics-long-range-benchmark`."""
    import datasets
    from datasets import load_dataset

    # Ensure `downloads/` exists inside HF datasets cache (LRB script calls urlretrieve directly without mkdir).
    cache_roots = [
        getattr(datasets.config, "HF_DATASETS_CACHE", None),
        os.environ.get("HF_DATASETS_CACHE"),
        os.path.expanduser("~/.cache/huggingface/datasets"),
    ]
    for root in cache_roots:
        if root:
            (Path(str(root)) / "downloads").mkdir(parents=True, exist_ok=True)

    # Request at least the desired context length from the benchmark.
    # Different `datasets` versions accept `name=...` or `task_name=...`; try trust_remote_code=True first.
    ds = None
    last_err: Exception | None = None
    for kw in (
        {"name": task_name, "sequence_length": sequence_length, "trust_remote_code": True},
        {"task_name": task_name, "sequence_length": sequence_length, "trust_remote_code": True},
        {"name": task_name, "sequence_length": sequence_length},
        {"task_name": task_name, "sequence_length": sequence_length},
    ):
        try:
            ds = load_dataset("InstaDeepAI/genomics-long-range-benchmark", **kw)
            break
        except Exception as exc:
            last_err = exc
    if ds is None:
        raise RuntimeError(
            f"Failed to load InstaDeepAI/genomics-long-range-benchmark ({task_name}, L={sequence_length}): {last_err}"
        )
    split = ds["test"] if "test" in ds else (ds["validation"] if "validation" in ds else ds["train"])
    cols = set(split.column_names)
    ref_col = next(
        (c for c in ("ref_forward_sequence", "ref sequence", "ref_sequence", "ref_seq", "ref") if c in cols), None
    )
    alt_col = next(
        (c for c in ("alt_forward_sequence", "alt sequence", "alt_sequence", "alt_seq", "alt") if c in cols), None
    )
    lbl_col = "label" if "label" in cols else "target"
    if ref_col is None or alt_col is None:
        raise KeyError(f"Could not locate ref/alt sequence columns in {sorted(cols)}")

    n = len(split)
    idxs = list(range(n))
    if max_samples is not None and n > max_samples:
        rng = random.Random(seed)
        rng.shuffle(idxs)
        idxs = sorted(idxs[:max_samples])

    variants: list[dict[str, Any]] = []
    for i in idxs:
        row = split[i]
        variants.append(
            {
                "ref_seq": str(row[ref_col]),
                "alt_seq": str(row[alt_col]),
                "label": int(row[lbl_col]),
                "chrom": str(row.get("chromosome", "")),
                "pos": int(row.get("position", -1)) if row.get("position") is not None else -1,
            }
        )
    return variants


def load_clinvar_vcf_variants(
    vcf_path: str | Path,
    fasta_path: str | Path,
    max_context_len: int = 32768,
    max_samples: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Extract balanced high-confidence Pathogenic vs. Benign SNVs from ClinVar GRCh38 VCF + FASTA."""
    from deltakmer.data import iter_fasta_sequences

    opener = gzip.open if str(vcf_path).endswith(".gz") else open
    pathogenic: list[tuple[str, int, str, str]] = []
    benign: list[tuple[str, int, str, str]] = []

    with opener(vcf_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            chrom, pos_s, _, ref, alt, _, _, info = parts[:8]
            # Keep clean biallelic SNVs only
            if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
                continue
            info_map: dict[str, str] = {}
            for item in info.split(";"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    info_map[k] = v
            clnsig = info_map.get("CLNSIG", "")
            revstat = info_map.get("CLNREVSTAT", "")
            # Require at least 1-star review status
            if "no_assertion" in revstat or not revstat:
                continue
            chrom_norm = chrom if chrom.startswith("chr") else f"chr{chrom}"
            pos0 = int(pos_s) - 1  # 0-based coordinate
            if clnsig in ("Pathogenic", "Pathogenic/Likely_pathogenic"):
                pathogenic.append((chrom_norm, pos0, ref, alt))
            elif clnsig in ("Benign", "Benign/Likely_benign"):
                benign.append((chrom_norm, pos0, ref, alt))

    by_chrom: dict[str, list[tuple[int, str, str, int]]] = {}
    for c, p, r, a in pathogenic:
        by_chrom.setdefault(c, []).append((p, r, a, 1))
    for c, p, r, a in benign:
        by_chrom.setdefault(c, []).append((p, r, a, 0))

    half = max_context_len // 2
    matched_path: list[dict[str, Any]] = []
    matched_benign: list[dict[str, Any]] = []
    for chrom, seq in iter_fasta_sequences(fasta_path):
        chrom_norm = chrom if chrom.startswith("chr") else f"chr{chrom}"
        items = by_chrom.get(chrom_norm)
        if not items:
            continue
        seq_len = len(seq)
        for pos0, ref, alt, lbl in items:
            if pos0 < half or pos0 + half >= seq_len:
                continue
            win = seq[pos0 - half : pos0 - half + max_context_len].upper()
            if win[half] != ref:
                continue
            alt_win = win[:half] + alt + win[half + 1 :]
            rec = {
                "ref_seq": win,
                "alt_seq": alt_win,
                "label": lbl,
                "chrom": chrom_norm,
                "pos": pos0 + 1,
            }
            if lbl == 1:
                matched_path.append(rec)
            else:
                matched_benign.append(rec)

    rng = random.Random(seed)
    rng.shuffle(matched_path)
    rng.shuffle(matched_benign)
    per_class = min(len(matched_path), len(matched_benign), max_samples // 2)
    variants = matched_path[:per_class] + matched_benign[:per_class]
    rng.shuffle(variants)
    return variants


def load_splice_donor_positive_control(
    max_samples: int = 200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Construct balanced canonical splice-donor GT->AT vs. decoy GT->AT control SNVs from `splice_sites_donors`."""
    _, _, test_seqs, test_lbls = load_nt_task_splits("splice_sites_donors", seed=seed)
    by_cls: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for seq, lbl in zip(test_seqs, test_lbls):
        s_u = seq.upper()
        mid = len(s_u) // 2
        best_pos = None
        for d in range(0, 16):
            for cand in ((mid,) if d == 0 else (mid + d, mid - d)):
                if 0 <= cand and cand + 2 <= len(s_u) and s_u[cand : cand + 2] == "GT":
                    best_pos = cand
                    break
            if best_pos is not None:
                break
        if best_pos is None:
            continue
        alt_seq = s_u[:best_pos] + "A" + s_u[best_pos + 1 :]
        by_cls.setdefault(int(lbl), []).append(
            {
                "ref_seq": s_u,
                "alt_seq": alt_seq,
                "label": int(lbl),
                "chrom": "splice_sites_donors",
                "pos": best_pos,
            }
        )
    per_cls = max(1, max_samples // 2)
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for cls in (1, 0):
        pool = by_cls.get(cls, [])
        if len(pool) > per_cls:
            idxs = sorted(rng.sample(range(len(pool)), per_cls))
            pool = [pool[i] for i in idxs]
        out.extend(pool)
    return out


def _summarize_vep_context_metrics(
    tname: str,
    labels: Sequence[int],
    llrs: Sequence[float],
    rc_llr_stats: dict[str, Any],
    elapsed_sec: float,
) -> dict[str, Any]:
    neg_llr = [-x for x in llrs]
    abs_llr = [abs(x) for x in llrs]
    primary_is_abs = "eqtl" in tname.lower()
    primary_scores = abs_llr if primary_is_abs else neg_llr
    pos_llrs = [x for x, y in zip(llrs, labels) if y == 1]
    neg_cls_llrs = [x for x, y in zip(llrs, labels) if y == 0]
    return {
        "oom": False,
        "n_evaluated": len(labels),
        "n_pos": len(pos_llrs),
        "n_neg": len(neg_cls_llrs),
        "primary_score": "abs_llr" if primary_is_abs else "neg_llr",
        "auroc": round(compute_binary_auroc(labels, primary_scores), 6),
        "auprc": round(compute_binary_auprc(labels, primary_scores), 6),
        "auroc_neg_llr": round(compute_binary_auroc(labels, neg_llr), 6),
        "auprc_neg_llr": round(compute_binary_auprc(labels, neg_llr), 6),
        "auroc_abs_llr": round(compute_binary_auroc(labels, abs_llr), 6),
        "auprc_abs_llr": round(compute_binary_auprc(labels, abs_llr), 6),
        "mean_llr": round(sum(llrs) / max(1, len(llrs)), 6),
        "mean_llr_pos": round(sum(pos_llrs) / len(pos_llrs), 6) if pos_llrs else None,
        "mean_llr_neg": round(sum(neg_cls_llrs) / len(neg_cls_llrs), 6) if neg_cls_llrs else None,
        **rc_llr_stats,
        "elapsed_sec": round(elapsed_sec, 2),
    }


# ---------------------------------------------------------------------------
# PyTorch Runtime Helpers (Imported Lazily so --help / --dry-run need no torch)
# ---------------------------------------------------------------------------

def _set_seed_torch(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode_batch(
    seqs: Sequence[str],
    tok: DNATokenizer,
    max_len: int | None = None,
) -> tuple[Any, Any]:
    import torch

    encoded = [tok.encode(s[:max_len] if max_len else s) for s in seqs]
    batch_max = max((len(x) for x in encoded), default=1)
    # Round up to multiple of 8 for clean tensor-core alignment if > 0
    ids = torch.full((len(encoded), batch_max), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(encoded), batch_max), dtype=torch.long)
    for i, row in enumerate(encoded):
        if row:
            ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
            mask[i, : len(row)] = 1
    return ids, mask


def truncate_and_reverse_complement(
    seqs: Sequence[str],
    max_len: int | None = None,
) -> list[str]:
    """Truncate each sequence to `max_len` BEFORE taking reverse-complement.

    Guarantees RC consistency checks compare `f(x[:L])` against `f(RC(x[:L]))`
    rather than `f(RC(x)[:L])`.
    """
    return [reverse_complement_str(s[:max_len] if max_len else s) for s in seqs]


def iter_equal_length_index_batches(
    seqs: Sequence[str],
    batch_size: int,
    max_len: int | None = None,
) -> list[list[int]]:
    """Group sequence indices into exact equal-length batches (zero PAD tokens per batch).

    Eliminates asymmetric right-padding perturbations on variable-length benchmarks
    (e.g. Genomic Benchmarks GB-8) while keeping full batching efficiency on fixed-length
    benchmarks (e.g. NT-18).
    """
    by_len: dict[int, list[int]] = {}
    for idx, s in enumerate(seqs):
        eff_len = min(len(s), max_len) if max_len else len(s)
        by_len.setdefault(eff_len, []).append(idx)

    batches: list[list[int]] = []
    for length in sorted(by_len.keys()):
        idxs = by_len[length]
        for start in range(0, len(idxs), batch_size):
            batches.append(idxs[start : start + batch_size])
    return batches


def extract_pooled_embeddings(
    backbone: Any,
    sequences: Sequence[str],
    batch_size: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    max_len: int | None = None,
) -> Any:
    """Extract exact RC-invariant mean-pooled embeddings `0.5 * (h_fwd + h_rc)` with zero-pad length bucketing."""
    import torch

    tok = DNATokenizer()
    backbone.eval()
    n = len(sequences)
    if n == 0:
        return torch.empty((0, backbone.cfg.d_model), dtype=torch.float32)

    out_tensor: Any = None
    index_batches = iter_equal_length_index_batches(sequences, batch_size, max_len=max_len)
    with torch.no_grad():
        for idx_batch in index_batches:
            batch_seqs = [sequences[i] for i in idx_batch]
            ids, mask = _encode_batch(batch_seqs, tok, max_len=max_len)
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                h_fwd, h_rc = backbone(ids)
                h = 0.5 * (h_fwd + h_rc)
                m = mask.unsqueeze(-1).to(h.dtype)
                pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            pooled_cpu = pooled.float().cpu()
            if out_tensor is None:
                out_tensor = torch.empty((n, pooled_cpu.shape[1]), dtype=torch.float32)
            for local_i, orig_i in enumerate(idx_batch):
                out_tensor[orig_i] = pooled_cpu[local_i]
    return out_tensor


def run_linear_probe_seed(
    x_train: Any,
    y_train: Sequence[int],
    x_val: Any,
    y_val: Sequence[int],
    x_test: Any,
    y_test: Sequence[int],
    num_labels: int,
    seed: int,
    device: Any,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    select_metric: str = "mcc",
    x_test_rc: Any = None,
) -> dict[str, Any]:
    """Train a linear probe on frozen RC-invariant embeddings with val early stopping."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _set_seed_torch(seed)
    d_in = x_train.shape[1]

    # Standardize features strictly using training split statistics (zero val/test leakage!)
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True).clamp(min=1e-6)
    xtr = ((x_train - mean) / std).to(device)
    xva = ((x_val - mean) / std).to(device)
    xte = ((x_test - mean) / std).to(device)
    ytr = torch.tensor(y_train, dtype=torch.long, device=device)

    head = nn.Linear(d_in, num_labels).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    best_epoch = 0

    n_train = xtr.shape[0]
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            val_logits = head(xva)
            val_probs = F.softmax(val_logits, dim=-1).cpu().tolist()
            val_preds = val_logits.argmax(dim=-1).cpu().tolist()
        val_m = compute_classification_metrics(y_val, val_preds, val_probs)
        score = val_m.get(select_metric, val_m["mcc"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    with torch.no_grad():
        test_logits = head(xte)
        test_probs = F.softmax(test_logits, dim=-1).cpu().tolist()
        test_preds = test_logits.argmax(dim=-1).cpu().tolist()

    test_m = compute_classification_metrics(y_test, test_preds, test_probs)
    if x_test_rc is not None:
        xte_rc = ((x_test_rc - mean) / std).to(device)
        with torch.no_grad():
            rc_logits = head(xte_rc)
            rc_probs = F.softmax(rc_logits, dim=-1).cpu().tolist()
            rc_preds = rc_logits.argmax(dim=-1).cpu().tolist()
        test_m.update(compute_rc_consistency(test_preds, rc_preds, test_probs, rc_probs))
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_score": round(best_score, 6),
        "test_metrics": test_m,
    }


def _disable_grad_checkpointing(obj: Any) -> None:
    """Disable gradient_checkpointing on a config, model, backbone, and all submodules."""
    if obj is None:
        return
    if hasattr(obj, "set_gradient_checkpointing"):
        try:
            obj.set_gradient_checkpointing(False)
        except Exception:
            pass
    if hasattr(obj, "gradient_checkpointing"):
        try:
            setattr(obj, "gradient_checkpointing", False)
        except Exception:
            pass
    for cfg_attr in ("cfg", "config"):
        sub_cfg = getattr(obj, cfg_attr, None)
        if sub_cfg is not None and hasattr(sub_cfg, "gradient_checkpointing"):
            try:
                setattr(sub_cfg, "gradient_checkpointing", False)
            except Exception:
                pass
    modules_fn = getattr(obj, "modules", None)
    if callable(modules_fn):
        for mod in modules_fn():
            if hasattr(mod, "set_gradient_checkpointing"):
                try:
                    mod.set_gradient_checkpointing(False)
                except Exception:
                    pass
            if hasattr(mod, "gradient_checkpointing"):
                try:
                    setattr(mod, "gradient_checkpointing", False)
                except Exception:
                    pass


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_sanitize_for_json(payload), indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def run_finetune_seed(
    model_cfg: Any,
    backbone_sd: dict[str, Any] | None,
    train_seqs: Sequence[str],
    train_lbls: Sequence[int],
    val_seqs: Sequence[str],
    val_lbls: Sequence[int],
    test_seqs: Sequence[str],
    test_lbls: Sequence[int],
    num_labels: int,
    seed: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    max_len: int | None = None,
    select_metric: str = "mcc",
    prefer_fla: bool = True,
    measure_rc_flip: bool = True,
    max_tokens_per_microbatch: int = 32768,
    task_label: str = "",
    disable_grad_checkpoint: bool = False,
) -> dict[str, Any]:
    """Full fine-tuning of DeltaKmerForSequenceClassification with val selection and OOM-safe microbatching."""
    import gc
    import torch
    import torch.nn.functional as F

    from deltakmer.model import DeltaKmerForSequenceClassification

    _set_seed_torch(seed)
    tok = DNATokenizer()
    model = None
    optimizer = None
    scaler = None
    try:
        if disable_grad_checkpoint:
            _disable_grad_checkpointing(model_cfg)
        model = DeltaKmerForSequenceClassification(
            model_cfg, num_labels=num_labels, prefer_fla=prefer_fla
        ).to(device)
        if disable_grad_checkpoint:
            _disable_grad_checkpointing(model)
        if backbone_sd is not None:
            missing, unexpected = model.backbone.load_state_dict(backbone_sd, strict=False)
            if missing or unexpected:
                print(f"[eval:ft] backbone load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        use_scaler = device.type == "cuda" and use_amp and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        # Keep effective batch size identical while capping microbatch tokens to prevent CUDA OOM
        max_seq_obs = max((min(len(s), max_len) if max_len else len(s) for s in train_seqs), default=1)
        raw_micro = max(1, min(batch_size, max_tokens_per_microbatch // max(1, max_seq_obs)))
        n_accum = math.ceil(batch_size / raw_micro)
        micro_bs = math.ceil(batch_size / n_accum)
        steps_per_epoch = max(1, math.ceil(len(train_seqs) / batch_size))
        total_steps = epochs * steps_per_epoch
        warmup_steps = max(1, int(0.1 * total_steps))

        def _lr_scale(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        def _predict(seqs: Sequence[str]) -> tuple[list[int], list[list[float]]]:
            model.eval()
            n = len(seqs)
            preds: list[int] = [0] * n
            probs: list[list[float]] = [[] for _ in range(n)]
            pred_bs = max(1, min(batch_size, (max_tokens_per_microbatch * 2) // max(1, max_seq_obs)))
            index_batches = iter_equal_length_index_batches(seqs, pred_bs, max_len=max_len)
            with torch.no_grad():
                for idx_batch in index_batches:
                    b_seqs = [seqs[j] for j in idx_batch]
                    ids, mask = _encode_batch(b_seqs, tok, max_len=max_len)
                    ids = ids.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        logits = model(ids, attention_mask=mask)["logits"]
                    p_list = F.softmax(logits.float(), dim=-1).cpu().tolist()
                    pred_list = logits.argmax(dim=-1).cpu().tolist()
                    for local_i, orig_i in enumerate(idx_batch):
                        probs[orig_i] = p_list[local_i]
                        preds[orig_i] = int(pred_list[local_i])
            return preds, probs

        best_score = -1e9
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = 0
        global_step = 0
        rng = random.Random(seed)
        order = list(range(len(train_seqs)))

        for epoch in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                batch_idx = order[i : i + batch_size]
                cur_lr = lr * _lr_scale(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.zero_grad(set_to_none=True)
                n_batch = len(batch_idx)
                for m_start in range(0, n_batch, micro_bs):
                    sub_idx = batch_idx[m_start : m_start + micro_bs]
                    weight = len(sub_idx) / n_batch
                    b_seqs = [train_seqs[j] for j in sub_idx]
                    b_lbls = torch.tensor([train_lbls[j] for j in sub_idx], dtype=torch.long, device=device)
                    ids, mask = _encode_batch(b_seqs, tok, max_len=max_len)
                    ids = ids.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        loss = model(ids, attention_mask=mask, labels=b_lbls)["loss"] * weight
                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                global_step += 1

            val_preds, val_probs = _predict(val_seqs)
            val_m = compute_classification_metrics(val_lbls, val_preds, val_probs)
            score = val_m.get(select_metric, val_m["mcc"])
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[eval:ft] {task_label} seed={seed} ep={epoch}/{epochs} "
                f"val_{select_metric}={score:.4f} (micro_bs={micro_bs}, {time.time() - ep_t0:.1f}s)",
                flush=True,
            )

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        test_preds, test_probs = _predict(test_seqs)
        test_m = compute_classification_metrics(test_lbls, test_preds, test_probs)
        if measure_rc_flip:
            test_seqs_rc = truncate_and_reverse_complement(test_seqs, max_len=max_len)
            rc_preds, rc_probs = _predict(test_seqs_rc)
            test_m.update(compute_rc_consistency(test_preds, rc_preds, test_probs, rc_probs))
        return {
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_score": round(best_score, 6),
            "test_metrics": test_m,
        }
    finally:
        del model, optimizer, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _mode_entry_complete(mode_obj: Any, expected_seeds: Sequence[int] | None = None) -> bool:
    if not isinstance(mode_obj, dict) or mode_obj.get("partial", False):
        return False
    if expected_seeds is None:
        return True
    runs = mode_obj.get("runs")
    if not isinstance(runs, list):
        return False
    done_seeds = {
        int(r["seed"])
        for r in runs
        if isinstance(r, dict) and "seed" in r and isinstance(r.get("test_metrics"), dict)
    }
    return all(int(s) in done_seeds for s in expected_seeds) and isinstance(mode_obj.get("summary"), dict)


def _extract_resumed_seed_runs(prev_entry: Any, mode_key: str, expected_seeds: Sequence[int]) -> dict[int, dict[str, Any]]:
    if not isinstance(prev_entry, dict):
        return {}
    mode_obj = prev_entry.get(mode_key)
    if not isinstance(mode_obj, dict):
        return {}
    runs = mode_obj.get("runs")
    if not isinstance(runs, list):
        return {}
    expected_set = {int(s) for s in expected_seeds}
    out: dict[int, dict[str, Any]] = {}
    for r in runs:
        if isinstance(r, dict) and "seed" in r and isinstance(r.get("test_metrics"), dict):
            s = int(r["seed"])
            if s in expected_set:
                out[s] = r
    return out


def _task_entry_complete(entry: Any, mode: str, expected_seeds: Sequence[int] | None = None) -> bool:
    if not isinstance(entry, dict):
        return False
    needed = ("linear_probe", "finetune") if mode == "both" else (mode,)
    return all(_mode_entry_complete(entry.get(k), expected_seeds) for k in needed)


def _load_resumed_suite_tasks(out_path: Path, resume: bool) -> dict[str, dict[str, Any]]:
    if not resume or not out_path.exists():
        return {}
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[eval:resume] Warning: could not parse {out_path} ({exc}); starting fresh", flush=True)
        return {}
    suites = data.get("suites")
    if not isinstance(suites, dict):
        return {}
    resumed: dict[str, dict[str, Any]] = {}
    for suite_key, suite_val in suites.items():
        if isinstance(suite_val, dict) and isinstance(suite_val.get("tasks"), dict):
            resumed[str(suite_key)] = dict(suite_val["tasks"])
    return resumed


def evaluate_classification_suite(
    suite_name: str,
    tasks: list[str],
    loader_fn: Any,
    model_cfg: Any,
    backbone_sd: dict[str, Any] | None,
    args: argparse.Namespace,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    on_task_complete: Any = None,
    initial_task_reports: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run linear_probe / finetune / both across all tasks in a classification suite."""
    import gc
    import torch

    from deltakmer.model import DeltaKmerBackbone

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    select_metric = "mcc" if suite_name in ("nt18", "nt3") else "accuracy"

    backbone = None
    backbone_max_seq_len = 0

    task_reports: dict[str, Any] = dict(initial_task_reports or {})
    for task in tasks:
        if _task_entry_complete(task_reports.get(task), args.mode, expected_seeds=seeds):
            print(f"[eval:{suite_name}] Resuming: skipping completed '{task}'", flush=True)
            continue
        prev_entry = task_reports.get(task) if isinstance(task_reports.get(task), dict) else {}
        prev_elapsed = float(prev_entry.get("elapsed_sec", 0.0) or 0.0)
        t0 = time.time()
        print(f"[eval:{suite_name}] Loading task '{task}'...", flush=True)
        train_all_s, train_all_y, test_s, test_y = loader_fn(
            task,
            max_train_samples=args.max_train_samples,
            max_test_samples=args.max_test_samples,
            seed=seeds[0],
        )
        # Normalize labels to contiguous 0..C-1 cleanly
        uniq = sorted(set(train_all_y) | set(test_y))
        remap = {v: i for i, v in enumerate(uniq)}
        train_all_y = [remap[v] for v in train_all_y]
        test_y = [remap[v] for v in test_y]
        num_labels = len(uniq)

        # Ensure model_cfg.max_seq_len covers longest task sequence (within optional cap)
        max_obs = max((len(s) for s in train_all_s), default=0)
        max_obs = max(max_obs, max((len(s) for s in test_s), default=0))
        eff_max = min(max_obs, args.max_seq_len) if args.max_seq_len else max_obs
        if eff_max > model_cfg.max_seq_len:
            model_cfg.max_seq_len = eff_max

        entry: dict[str, Any] = {
            "num_labels": num_labels,
            "n_train_total": len(train_all_s),
            "n_test": len(test_s),
            "max_seq_len_obs": eff_max,
        }

        if args.mode in ("linear_probe", "both"):
            if _mode_entry_complete(prev_entry.get("linear_probe"), expected_seeds=seeds):
                entry["linear_probe"] = prev_entry["linear_probe"]
                print(f"[eval:{suite_name}:lp] Resuming: keeping completed linear_probe for '{task}'", flush=True)
            else:
                if backbone is None or model_cfg.max_seq_len > backbone_max_seq_len:
                    if args.no_grad_checkpoint:
                        _disable_grad_checkpointing(model_cfg)
                    backbone = DeltaKmerBackbone(model_cfg, prefer_fla=not args.no_fla)
                    if backbone_sd is not None:
                        backbone.load_state_dict(backbone_sd, strict=False)
                    if args.no_grad_checkpoint:
                        _disable_grad_checkpointing(backbone)
                    backbone_max_seq_len = model_cfg.max_seq_len
                backbone = backbone.to(device)
                backbone.eval()
                eff_emb_bs = max(1, min(args.embed_batch_size, (args.ft_max_tokens_per_batch * 2) // max(1, eff_max)))
                # Extract embeddings once for train_all and test, then slice by seed split
                x_train_all = extract_pooled_embeddings(
                    backbone, train_all_s, eff_emb_bs, device, use_amp, amp_dtype, max_len=args.max_seq_len
                )
                x_test = extract_pooled_embeddings(
                    backbone, test_s, eff_emb_bs, device, use_amp, amp_dtype, max_len=args.max_seq_len
                )
                x_test_rc = None
                if not args.no_rc_check:
                    test_s_rc = truncate_and_reverse_complement(test_s, max_len=args.max_seq_len)
                    x_test_rc = extract_pooled_embeddings(
                        backbone, test_s_rc, eff_emb_bs, device, use_amp, amp_dtype, max_len=args.max_seq_len
                    )
                # Offload frozen backbone to CPU before fine-tuning to maximize available VRAM
                backbone = backbone.cpu()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                lp_runs = []
                for seed in seeds:
                    # Split indices deterministically without leakage
                    idxs = list(range(len(train_all_s)))
                    tr_idx_str, tr_y, va_idx_str, va_y = stratified_train_val_split(
                        [str(i) for i in idxs], train_all_y, val_ratio=args.val_ratio, seed=seed
                    )
                    tr_idx = [int(i) for i in tr_idx_str]
                    va_idx = [int(i) for i in va_idx_str]
                    res = run_linear_probe_seed(
                        x_train_all[tr_idx],
                        tr_y,
                        x_train_all[va_idx],
                        va_y,
                        x_test,
                        test_y,
                        num_labels=num_labels,
                        seed=seed,
                        device=device,
                        epochs=args.probe_epochs,
                        batch_size=args.probe_batch_size,
                        lr=args.probe_lr,
                        weight_decay=args.weight_decay,
                        select_metric=select_metric,
                        x_test_rc=x_test_rc,
                    )
                    lp_runs.append(res)
                entry["linear_probe"] = {
                    "runs": lp_runs,
                    "summary": summarize_seed_metrics([r["test_metrics"] for r in lp_runs]),
                }
                print(
                    f"[eval:{suite_name}:lp] '{task}' mcc={entry['linear_probe']['summary'].get('mcc', {}).get('mean')} "
                    f"rc_flip={entry['linear_probe']['summary'].get('rc_flip_rate', {}).get('mean')}",
                    flush=True,
                )
                if args.mode == "both" and on_task_complete is not None:
                    entry["elapsed_sec"] = round(prev_elapsed + (time.time() - t0), 2)
                    task_reports[task] = entry
                    on_task_complete(suite_name, task_reports)

        if args.mode in ("finetune", "both"):
            ft_runs_by_seed = _extract_resumed_seed_runs(prev_entry, "finetune", seeds)
            for seed in seeds:
                if seed in ft_runs_by_seed:
                    print(f"[eval:{suite_name}:ft] Resuming '{task}': skipping completed seed={seed}", flush=True)
                    continue
                tr_s, tr_y, va_s, va_y = stratified_train_val_split(
                    train_all_s, train_all_y, val_ratio=args.val_ratio, seed=seed
                )
                res = run_finetune_seed(
                    model_cfg=model_cfg,
                    backbone_sd=backbone_sd,
                    train_seqs=tr_s,
                    train_lbls=tr_y,
                    val_seqs=va_s,
                    val_lbls=va_y,
                    test_seqs=test_s,
                    test_lbls=test_y,
                    num_labels=num_labels,
                    seed=seed,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    epochs=args.ft_epochs,
                    batch_size=args.ft_batch_size,
                    lr=args.ft_lr,
                    weight_decay=args.weight_decay,
                    grad_clip=args.grad_clip,
                    max_len=args.max_seq_len,
                    select_metric=select_metric,
                    prefer_fla=not args.no_fla,
                    measure_rc_flip=not args.no_rc_check,
                    max_tokens_per_microbatch=args.ft_max_tokens_per_batch,
                    task_label=f"{suite_name}:{task}",
                    disable_grad_checkpoint=args.no_grad_checkpoint,
                )
                ft_runs_by_seed[seed] = res
                ordered_ft_runs = [ft_runs_by_seed[s] for s in seeds if s in ft_runs_by_seed]
                all_seeds_done = all(s in ft_runs_by_seed for s in seeds)
                ft_payload: dict[str, Any] = {
                    "runs": ordered_ft_runs,
                    "summary": summarize_seed_metrics([r["test_metrics"] for r in ordered_ft_runs]),
                }
                if not all_seeds_done:
                    ft_payload["partial"] = True
                entry["finetune"] = ft_payload
                entry["elapsed_sec"] = round(prev_elapsed + (time.time() - t0), 2)
                task_reports[task] = entry
                if on_task_complete is not None:
                    on_task_complete(suite_name, task_reports)
            if "finetune" not in entry and ft_runs_by_seed:
                ordered_ft_runs = [ft_runs_by_seed[s] for s in seeds if s in ft_runs_by_seed]
                entry["finetune"] = {
                    "runs": ordered_ft_runs,
                    "summary": summarize_seed_metrics([r["test_metrics"] for r in ordered_ft_runs]),
                }

        entry["elapsed_sec"] = round(prev_elapsed + (time.time() - t0), 2)
        task_reports[task] = entry
        print(f"[eval:{suite_name}] Finished '{task}' in {entry['elapsed_sec']}s", flush=True)
        if on_task_complete is not None:
            on_task_complete(suite_name, task_reports)

    # Aggregate across tasks
    aggregate: dict[str, Any] = {}
    for mode_key in ("linear_probe", "finetune"):
        if not any(mode_key in v for v in task_reports.values()):
            continue
        agg_mode: dict[str, float] = {}
        for metric_name in ("mcc", "macro_f1", "accuracy", "auroc", "rc_flip_rate"):
            vals = [
                v[mode_key]["summary"][metric_name]["mean"]
                for v in task_reports.values()
                if mode_key in v and metric_name in v[mode_key]["summary"]
            ]
            if vals:
                agg_mode[f"avg_{metric_name}"] = round(sum(vals) / len(vals), 6)
        prob_diffs = [
            v[mode_key]["summary"]["rc_prob_max_abs_diff"]["max"]
            for v in task_reports.values()
            if mode_key in v and "rc_prob_max_abs_diff" in v[mode_key]["summary"]
        ]
        if prob_diffs:
            agg_mode["max_rc_prob_abs_diff"] = round(max(prob_diffs), 8)
        aggregate[mode_key] = agg_mode

    return {"tasks": task_reports, "aggregate": aggregate}


# ---------------------------------------------------------------------------
# Held-Out Chromosome Identical-Batch MLM Test Suite (--suite mlm_test)
# ---------------------------------------------------------------------------

def evaluate_mlm_test_suite(
    model_cfg: Any,
    full_sd: dict[str, Any] | None,
    args: argparse.Namespace,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
) -> dict[str, Any]:
    """Evaluate exact MLM loss, perplexity, accuracy, and RC logit consistency on identical held-out chromosome batches."""
    import gc
    import hashlib
    import torch
    import torch.nn.functional as F

    from deltakmer.data import apply_mlm_mask_ids, iter_fasta_sequences
    from deltakmer.model import DeltaKmerForMaskedLM
    from deltakmer.tokenizer import A_ID, C_ID, DNATokenizer, G_ID, T_ID

    seq_len = int(args.mlm_seq_len)
    if model_cfg.max_seq_len < seq_len:
        model_cfg.max_seq_len = seq_len

    fasta_path = Path(args.mlm_fasta) if args.mlm_fasta else Path("/content/data/grch38/test.fa")
    if not fasta_path.exists():
        raise FileNotFoundError(
            f"Held-out MLM FASTA not found at {fasta_path}. Pass `--mlm-fasta /path/to/test.fa` "
            "(or prepare chr22 via `scripts/prepare_grch38.py --chr22-only`)."
        )

    allowed_chroms = {
        (c.strip() if c.strip().startswith("chr") else f"chr{c.strip()}")
        for c in str(args.mlm_chroms).split(",")
        if c.strip()
    }
    n_target = int(args.mlm_batches) * int(args.mlm_batch_size)
    tok = DNATokenizer()
    raw_seqs: list[list[int]] = []
    for chrom, seq in iter_fasta_sequences(fasta_path):
        chrom_norm = chrom if chrom.startswith("chr") else f"chr{chrom}"
        if allowed_chroms and chrom_norm not in allowed_chroms:
            continue
        for start in range(0, len(seq) - seq_len + 1, seq_len):
            sub = seq[start : start + seq_len]
            if (sub.count("N") + sub.count("n")) > 0.1 * seq_len:
                continue
            raw_seqs.append(tok.encode(sub))
            if len(raw_seqs) >= n_target:
                break
        if len(raw_seqs) >= n_target:
            break
    if not raw_seqs:
        raise ValueError(f"No valid {seq_len} bp chunks found in {fasta_path} (chroms={sorted(allowed_chroms)}).")

    rng = random.Random(int(args.mlm_seed))
    batches: list[tuple[Any, Any]] = []
    hasher = hashlib.sha256()
    bs = int(args.mlm_batch_size)
    for i in range(0, len(raw_seqs), bs):
        chunk = raw_seqs[i : i + bs]
        inp_rows, lbl_rows = [], []
        for raw_ids in chunk:
            masked, labels = apply_mlm_mask_ids(raw_ids, mask_prob=float(args.mlm_mask_prob), rng=rng)
            inp_rows.append(masked)
            lbl_rows.append(labels)
        inp_t = torch.tensor(inp_rows, dtype=torch.long)
        lbl_t = torch.tensor(lbl_rows, dtype=torch.long)
        hasher.update(inp_t.numpy().tobytes())
        hasher.update(lbl_t.numpy().tobytes())
        batches.append((inp_t, lbl_t))
    batch_fingerprint = hasher.hexdigest()

    model = DeltaKmerForMaskedLM(model_cfg, prefer_fla=not args.no_fla).to(device)
    if full_sd is not None:
        missing, unexpected = model.load_state_dict(full_sd, strict=False)
        if missing or unexpected:
            print(f"[eval:mlm_test] load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()

    # Exact complement LUT on token IDs (0=PAD,1=MASK,2=N,3=A,4=C,5=G,6=T,7=BOS)
    comp_lut = torch.tensor([0, 1, 2, T_ID, G_ID, C_ID, A_ID, 7], dtype=torch.long, device=device)

    t0 = time.time()
    tot_loss_sum = 0.0
    tot_correct = 0
    tot_count = 0
    rc_prob_diffs: list[float] = []
    rc_loss_sum = 0.0
    fwd_loss_sub_sum = 0.0
    rc_count = 0
    rc_batches_max = 0 if args.no_rc_check else min(8, len(batches))

    with torch.no_grad():
        for b_idx, (inp_cpu, lbl_cpu) in enumerate(batches):
            inp = inp_cpu.to(device, non_blocking=True)
            lbl = lbl_cpu.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(inp)["logits"]  # [B, L, V]
            valid = lbl != -100
            token_loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                lbl.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape_as(lbl)
            b_loss_sum = float(token_loss[valid].sum().item())
            b_cnt = int(valid.sum().item())
            tot_loss_sum += b_loss_sum
            tot_count += b_cnt
            preds = logits.argmax(dim=-1)
            tot_correct += int((preds[valid] == lbl[valid]).sum().item())

            if b_idx < rc_batches_max:
                inp_rc = comp_lut[inp.flip(1)]
                lbl_rc = torch.where(lbl.flip(1) == -100, -100, comp_lut[lbl.flip(1).clamp(min=0)])
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits_rc = model(inp_rc)["logits"]
                loss_rc = F.cross_entropy(
                    logits_rc.float().reshape(-1, logits_rc.size(-1)),
                    lbl_rc.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                fwd_loss_sub_sum += b_loss_sum
                rc_loss_sum += float(loss_rc.item())
                rc_count += b_cnt

                probs_fwd = F.softmax(logits.float(), dim=-1)
                probs_rc_aligned = F.softmax(logits_rc.float(), dim=-1).flip(1)[..., comp_lut]
                if valid.any():
                    rc_prob_diffs.append(float((probs_fwd[valid] - probs_rc_aligned[valid]).abs().max().item()))

    mean_loss = tot_loss_sum / max(1, tot_count)
    ppl = math.exp(min(20.0, mean_loss))
    acc = tot_correct / max(1, tot_count)
    elapsed = round(time.time() - t0, 2)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = {
        "fasta": str(fasta_path),
        "chroms": sorted(allowed_chroms),
        "seq_len": seq_len,
        "n_batches": len(batches),
        "n_chunks": len(raw_seqs),
        "n_tokens_evaluated": tot_count,
        "mask_prob": float(args.mlm_mask_prob),
        "seed": int(args.mlm_seed),
        "batch_fingerprint_sha256": batch_fingerprint,
        "mlm_loss": round(mean_loss, 6),
        "perplexity": round(ppl, 6),
        "masked_accuracy": round(acc, 6),
        "rc_checked_batches": rc_batches_max,
        "rc_loss_abs_diff": round(abs(fwd_loss_sub_sum - rc_loss_sum) / max(1, rc_count), 8) if rc_count else 0.0,
        "rc_prob_max_abs_diff": round(max(rc_prob_diffs), 8) if rc_prob_diffs else 0.0,
        "elapsed_sec": elapsed,
    }
    print(
        f"[eval:mlm_test] loss={out['mlm_loss']} ppl={out['perplexity']} "
        f"acc={out['masked_accuracy']} rc_max_diff={out['rc_prob_max_abs_diff']} fp={batch_fingerprint[:12]}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Zero-Shot Long-Range Variant Effect Prediction (Masked LLR)
# ---------------------------------------------------------------------------

def evaluate_vep_suite(
    model_cfg: Any,
    full_sd: dict[str, Any] | None,
    args: argparse.Namespace,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
) -> dict[str, Any]:
    """Zero-shot masked log-likelihood ratio across context lengths [1k, 4k, 16k, 32k].

    For each variant `(ref, alt)` differing at position(s) `P`:
      1. Center-crop sequence pair to `context_len`.
      2. Replace `P` with `MASK_ID` (which automatically zeroes all overlapping
         3-mer/6-mer RC-PLE windows, guaranteeing zero target leakage).
      3. Compute `LLR = sum_{p in P} [log P(alt_p | ctx) - log P(ref_p | ctx)]`
         from normalized log-probabilities over canonical bases `{A, C, G, T}`.
      4. Report AUROC & AUPRC for both `-LLR` (deleteriousness) and `|LLR|` (disruption).
    """
    import gc
    import torch
    import torch.nn.functional as F

    from deltakmer.model import DeltaKmerForMaskedLM

    lengths = [int(x.strip()) for x in args.vep_lengths.split(",") if x.strip()]
    max_len = max(lengths)
    if model_cfg.max_seq_len < max_len:
        model_cfg.max_seq_len = max_len

    model = DeltaKmerForMaskedLM(model_cfg, prefer_fla=not args.no_fla).to(device)
    if full_sd is not None:
        missing, unexpected = model.load_state_dict(full_sd, strict=False)
        if missing or unexpected:
            print(f"[eval:vep] load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()

    tok = DNATokenizer()
    base_idx_tensor = torch.tensor(CANONICAL_BASE_IDS, dtype=torch.long, device=device)

    vep_tasks: list[tuple[str, list[dict[str, Any]]]] = []
    if args.vep_vcf and args.vep_fasta:
        print(f"[eval:vep] Loading ClinVar VCF ({args.vep_vcf}) + FASTA ({args.vep_fasta})...")
        variants = load_clinvar_vcf_variants(
            args.vep_vcf,
            args.vep_fasta,
            max_context_len=max_len,
            max_samples=args.vep_max_samples or 1000,
            seed=42,
        )
        vep_tasks.append(("clinvar_vcf", variants))
    else:
        task_names = [t.strip() for t in args.vep_tasks.split(",") if t.strip()]
        for tname in task_names:
            if tname == "splice_donor_pos_ctrl":
                print("[eval:vep] Loading 100+100 canonical splice-donor GT->AT positive control...")
                variants = load_splice_donor_positive_control(
                    max_samples=args.vep_max_samples or 200,
                    seed=42,
                )
            else:
                print(f"[eval:vep] Loading HF benchmark '{tname}' at max length {max_len}...")
                variants = load_vep_hf_variants(
                tname,
                sequence_length=max_len,
                max_samples=args.vep_max_samples,
                seed=42,
            )
            vep_tasks.append((tname, variants))

    results: dict[str, Any] = {"lengths": lengths, "tasks": {}}
    for tname, variants in vep_tasks:
        task_out: dict[str, Any] = {"n_variants_loaded": len(variants), "by_context_len": {}}
        for ctx_len in lengths:
            t0 = time.time()
            labels: list[int] = []
            llrs: list[float] = []
            oom_hit = False
            oom_msg = ""

            # Adapt batch size downward at long contexts to stay memory-safe
            eff_bsz = max(1, args.vep_batch_size // max(1, ctx_len // 4096))

            prepared: list[tuple[list[int], list[int], list[int], int, list[int]]] = []
            for v in variants:
                ref_w, alt_w, diffs = center_crop_variant_pair(v["ref_seq"], v["alt_seq"], ctx_len)
                if not diffs:
                    continue
                ref_ids = tok.encode(ref_w)
                alt_ids = tok.encode(alt_w)
                # Ensure all variant alleles are canonical A/C/G/T
                if any(ref_ids[p] not in CANONICAL_BASE_IDS or alt_ids[p] not in CANONICAL_BASE_IDS for p in diffs):
                    continue
                masked_ids = list(ref_ids)
                for p in diffs:
                    masked_ids[p] = MASK_ID
                prepared.append((masked_ids, ref_ids, alt_ids, int(v["label"]), diffs))

            try:
                with torch.no_grad():
                    for start in range(0, len(prepared), eff_bsz):
                        batch = prepared[start : start + eff_bsz]
                        inp = torch.tensor([b[0] for b in batch], dtype=torch.long, device=device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            logits = model(inp)["logits"]  # [B, L, V]
                        # Restrict log_softmax to canonical bases {A, C, G, T}
                        canon_logits = logits.float().index_select(dim=-1, index=base_idx_tensor)
                        canon_logp = F.log_softmax(canon_logits, dim=-1)  # [B, L, 4]

                        for bi, (_, ref_ids, alt_ids, lbl, diffs) in enumerate(batch):
                            llr_val = 0.0
                            for p in diffs:
                                r_c = CANONICAL_BASE_IDS.index(ref_ids[p])
                                a_c = CANONICAL_BASE_IDS.index(alt_ids[p])
                                llr_val += float(canon_logp[bi, p, a_c].item() - canon_logp[bi, p, r_c].item())
                            llrs.append(llr_val)
                            labels.append(lbl)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    oom_hit = True
                    oom_msg = str(exc).splitlines()[0]
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                else:
                    raise

            if oom_hit:
                task_out["by_context_len"][str(ctx_len)] = {
                    "oom": True,
                    "error": oom_msg,
                }
                continue

            # Optional empirical RC-equivariance check on VEP masked LLR
            rc_llr_stats: dict[str, Any] = {}
            if not args.no_rc_check and prepared:
                n_rc = min(len(prepared), args.rc_check_vep_max)
                rc_diffs_abs: list[float] = []
                with torch.no_grad():
                    for start in range(0, n_rc, eff_bsz):
                        sub = prepared[start : min(n_rc, start + eff_bsz)]
                        rc_inps = [tok.reverse_complement_ids(b[0]) for b in sub]
                        inp_rc = torch.tensor(rc_inps, dtype=torch.long, device=device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            logits_rc = model(inp_rc)["logits"]
                        canon_logp_rc = F.log_softmax(
                            logits_rc.float().index_select(dim=-1, index=base_idx_tensor), dim=-1
                        )
                        for bi, (_, ref_ids, alt_ids, _, diffs) in enumerate(sub):
                            seq_len_cur = len(ref_ids)
                            rc_ref_ids = tok.reverse_complement_ids(ref_ids)
                            rc_alt_ids = tok.reverse_complement_ids(alt_ids)
                            llr_rc = 0.0
                            for p in diffs:
                                p_rc = seq_len_cur - 1 - p
                                r_c = CANONICAL_BASE_IDS.index(rc_ref_ids[p_rc])
                                a_c = CANONICAL_BASE_IDS.index(rc_alt_ids[p_rc])
                                llr_rc += float(canon_logp_rc[bi, p_rc, a_c].item() - canon_logp_rc[bi, p_rc, r_c].item())
                            rc_diffs_abs.append(abs(llrs[start + bi] - llr_rc))
                rc_llr_stats = {
                    "rc_checked_n": n_rc,
                    "rc_llr_max_abs_diff": round(max(rc_diffs_abs), 8) if rc_diffs_abs else 0.0,
                    "rc_llr_mean_abs_diff": round(sum(rc_diffs_abs) / max(1, len(rc_diffs_abs)), 8),
                }

            task_out["by_context_len"][str(ctx_len)] = _summarize_vep_context_metrics(
                tname, labels, llrs, rc_llr_stats, time.time() - t0
            )
            print(
                f"[eval:vep] {tname} ctx={ctx_len} n={len(labels)} "
                f"auroc={task_out['by_context_len'][str(ctx_len)]['auroc']:.4f}"
            )
        results["tasks"][tname] = task_out
    return results


# ---------------------------------------------------------------------------
# External Published SOTA HuggingFace DNA Baselines (--hf-baseline)
# ---------------------------------------------------------------------------

def _load_hf_tokenizer(repo_id: str, trust_remote_code: bool = True) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        elif tok.unk_token is not None:
            tok.pad_token = tok.unk_token
        else:
            tok.add_special_tokens({"pad_token": "[PAD]"})
    return tok


def _hf_forward_hidden(encoder: Any, input_ids: Any, attention_mask: Any | None = None) -> Any:
    """Call an HF DNA backbone robustly (some models like HyenaDNA/Caduceus omit attention_mask)."""
    import inspect

    sig = inspect.signature(encoder.forward)
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None and "attention_mask" in sig.parameters:
        kwargs["attention_mask"] = attention_mask
    out = encoder(**kwargs)
    if isinstance(out, tuple):
        return out[0]
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    return out[0]


def _hf_fold_and_pool_hidden(
    encoder: Any,
    hidden: Any,
    attention_mask: Any | None = None,
) -> Any:
    """Fold Caduceus-PS (`rcps=True`) paired channels into exact RC-invariant dim before mean-pooling."""
    import torch

    if getattr(getattr(encoder, "config", None), "rcps", False) and hidden.shape[-1] % 2 == 0:
        half = hidden.shape[-1] // 2
        hidden = 0.5 * (hidden[..., :half] + torch.flip(hidden[..., half:], dims=[-1]))
    return _hf_pool_hidden(hidden, attention_mask)


def _hf_extract_logits(out: Any) -> Any:
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, tuple):
        return out[0]
    return out


def _patch_hf_cached_triton_modules() -> None:
    """Patch legacy Triton `tl.dot(..., trans_a/trans_b=True)` in cached HF custom code (e.g., DNABERT-2) for Triton >= 3.0."""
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
                print(f"[eval:hf] Patched Triton trans_a/trans_b syntax in {fp}", flush=True)
        except Exception:
            pass
    if patched_files:
        reloaded_dirs: dict[Path, Any] = {}
        for mod in list(sys.modules.values()):
            mod_file = getattr(mod, "__file__", None)
            if mod_file and str(Path(mod_file).resolve()) in patched_files:
                try:
                    reloaded = importlib.reload(mod)
                    reloaded_dirs[Path(mod_file).resolve().parent] = reloaded
                except Exception:
                    pass
        if reloaded_dirs:
            for mod in list(sys.modules.values()):
                mod_file = getattr(mod, "__file__", None)
                if not mod_file:
                    continue
                reloaded = reloaded_dirs.get(Path(mod_file).resolve().parent)
                if reloaded is not None and hasattr(mod, "flash_attn_qkvpacked_func"):
                    if getattr(mod, "flash_attn_qkvpacked_func", None) is not None and hasattr(reloaded, "flash_attn_qkvpacked_func"):
                        setattr(mod, "flash_attn_qkvpacked_func", getattr(reloaded, "flash_attn_qkvpacked_func"))


def _ensure_hf_mamba_shim() -> None:
    """Register a pure-PyTorch `mamba_ssm` compatibility shim ONLY if native `mamba_ssm` is missing.

    Enables loading published Caduceus-PS checkpoints (`kuleshov-group/caduceus-ps_*`) on
    environments without prebuilt `mamba_ssm`/`causal_conv1d` CUDA wheels (e.g. PyTorch 2.14 + CUDA 13).
    """
    import importlib.machinery
    import importlib.util
    import types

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

    def _norm_core(
        x: Any,
        weight: Any,
        bias: Any,
        residual: Any = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
        eps: float = 1e-5,
        is_rms: bool = True,
    ) -> Any:
        if residual is not None:
            x = x + residual
        out_res = x.float() if residual_in_fp32 else x
        if is_rms:
            xf = x.float()
            normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
            normed = normed * weight.float()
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
            return _norm_core(
                x, self.weight, self.bias, residual=residual, prenorm=prenorm, residual_in_fp32=residual_in_fp32, eps=self.eps, is_rms=True
            )

    def rms_norm_fn(
        x: Any, weight: Any, bias: Any, residual: Any = None, prenorm: bool = False, residual_in_fp32: bool = False, eps: float = 1e-5
    ) -> Any:
        return _norm_core(x, weight, bias, residual=residual, prenorm=prenorm, residual_in_fp32=residual_in_fp32, eps=eps, is_rms=True)

    def layer_norm_fn(
        x: Any, weight: Any, bias: Any, residual: Any = None, prenorm: bool = False, residual_in_fp32: bool = False, eps: float = 1e-5
    ) -> Any:
        return _norm_core(x, weight, bias, residual=residual, prenorm=prenorm, residual_in_fp32=residual_in_fp32, eps=eps, is_rms=False)

    def _chunked_ssm_scan(u: Any, dt: Any, A: Any, B: Any, C: Any, D: Any, chunk_size: int = 256) -> Any:
        # Exact Mamba-1 scan: h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * u_t
        bsz, seq_len, d_in = u.shape
        if seq_len == 0:
            return u.float() * D.float()
        d_state = A.shape[1]
        u_f = u.float()
        dt_f = dt.float()
        A_f = A.float()
        B_f = B.float()
        C_f = C.float()
        h_prev = torch.zeros((bsz, d_in, d_state), dtype=torch.float32, device=u.device)

        # Process bounded token windows per call so peak [B, K, chunk, d_in, N] VRAM stays < ~0.6 GB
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

            a_p = torch.exp(dt_k.unsqueeze(-1) * A_f)  # [B, K, c, d_in, N]
            b_p = (dt_k * u_k).unsqueeze(-1) * B_k.unsqueeze(3)  # [B, K, c, d_in, N]

            # Parallel intra-chunk Hillis-Steele prefix scan across all K chunks at once
            stride = 1
            while stride < chunk_size:
                a_next = a_p.clone()
                b_next = b_p.clone()
                b_next[:, :, stride:] = a_p[:, :, stride:] * b_p[:, :, :-stride] + b_p[:, :, stride:]
                a_next[:, :, stride:] = a_p[:, :, stride:] * a_p[:, :, :-stride]
                a_p, b_p = a_next, b_next
                stride <<= 1

            # Inter-chunk carry propagation over only K steps of [B, d_in, N]
            a_end = a_p[:, :, -1]
            b_end = b_p[:, :, -1]
            carries = [h_prev]
            cur = h_prev
            for k in range(n_chunks):
                cur = a_end[:, k] * cur + b_end[:, k]
                if k + 1 < n_chunks:
                    carries.append(cur)
            h_prev = cur
            h_start = torch.stack(carries, dim=1)  # [B, K, d_in, N]

            h_k = b_p + a_p * h_start.unsqueeze(2)
            y_k = (h_k * C_k.unsqueeze(3)).sum(dim=-1).reshape(bsz, n_chunks * chunk_size, d_in)
            ys.append(y_k[:, :w_len])

        y = torch.cat(ys, dim=1)
        return y + u_f * D.float()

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
        def __init__(
            self,
            d_model: int,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            dt_rank: Any = "auto",
            bias: bool = False,
            conv_bias: bool = True,
            layer_idx: Any = None,
            device: Any = None,
            dtype: Any = None,
            **kwargs: Any,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.d_state = d_state
            self.d_conv = d_conv
            self.expand = expand
            self.d_inner = int(expand * d_model)
            self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
            self.layer_idx = layer_idx
            fk = {"device": device, "dtype": dtype}

            self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias, **fk)
            self.conv1d = nn.Conv1d(
                self.d_inner, self.d_inner, bias=conv_bias, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1, **fk
            )
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **fk)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **fk)
            A = torch.arange(1, d_state + 1, dtype=torch.float32, device=device).unsqueeze(0).expand(self.d_inner, -1).contiguous()
            self.A_log = nn.Parameter(torch.log(A))
            self.D = nn.Parameter(torch.ones(self.d_inner, device=device, dtype=torch.float32))
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **fk)

        def forward(self, hidden_states: Any, inference_params: Any = None) -> Any:
            seq_len = hidden_states.shape[1]
            xz = self.in_proj(hidden_states)
            x, z = xz.chunk(2, dim=-1)
            x = F.silu(self.conv1d(x.transpose(1, 2))[..., :seq_len].transpose(1, 2))
            x_dbl = self.x_proj(x)
            dt_raw, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = F.softplus(self.dt_proj(dt_raw))
            A = -torch.exp(self.A_log.float())
            if _triton_scan_kernel is not None and x.is_cuda and not (torch.is_grad_enabled() and (x.requires_grad or dt.requires_grad)):
                y = _triton_ssm_scan(x, dt, A, B, C, self.D)
            else:
                y = _chunked_ssm_scan(x, dt, A, B, C, self.D)
            out = y.to(hidden_states.dtype) * F.silu(z)
            return self.out_proj(out)

    class _ShimBlock(nn.Module):
        def __init__(
            self,
            dim: int,
            mixer_cls: Any,
            norm_cls: Any = nn.LayerNorm,
            fused_add_norm: bool = False,
            residual_in_fp32: bool = False,
            **kwargs: Any,
        ) -> None:
            super().__init__()
            self.residual_in_fp32 = residual_in_fp32
            self.fused_add_norm = fused_add_norm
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
                hidden_states, residual = fn(
                    hidden_states, self.norm.weight, self.norm.bias, residual=residual, prenorm=True, residual_in_fp32=self.residual_in_fp32, eps=self.norm.eps
                )
            hidden_states = self.mixer(hidden_states, inference_params=inference_params)
            return hidden_states, residual

    def _make_mod(mod_name: str, is_pkg: bool = False) -> types.ModuleType:
        m = types.ModuleType(mod_name)
        m.__spec__ = importlib.machinery.ModuleSpec(mod_name, None, is_package=is_pkg)
        if is_pkg:
            m.__path__ = []
        return m

    pkg = _make_mod("mamba_ssm", is_pkg=True)
    mod_modules = _make_mod("mamba_ssm.modules", is_pkg=True)
    pkg.modules = mod_modules
    mod_mamba_simple = _make_mod("mamba_ssm.modules.mamba_simple")
    mod_mamba_simple.Mamba = _ShimMamba
    mod_mamba_simple.Block = _ShimBlock
    mod_modules.mamba_simple = mod_mamba_simple
    mod_block = _make_mod("mamba_ssm.modules.block")
    mod_block.Block = _ShimBlock
    mod_modules.block = mod_block
    mod_ops = _make_mod("mamba_ssm.ops", is_pkg=True)
    pkg.ops = mod_ops
    mod_triton = _make_mod("mamba_ssm.ops.triton", is_pkg=True)
    mod_ops.triton = mod_triton
    mod_ln1 = _make_mod("mamba_ssm.ops.triton.layernorm")
    mod_ln1.RMSNorm = _ShimRMSNorm
    mod_ln1.rms_norm_fn = rms_norm_fn
    mod_ln1.layer_norm_fn = layer_norm_fn
    mod_triton.layernorm = mod_ln1
    mod_ln2 = _make_mod("mamba_ssm.ops.triton.layer_norm")
    mod_ln2.RMSNorm = _ShimRMSNorm
    mod_ln2.rms_norm_fn = rms_norm_fn
    mod_ln2.layer_norm_fn = layer_norm_fn
    mod_triton.layer_norm = mod_ln2

    sys.modules["mamba_ssm"] = pkg
    sys.modules["mamba_ssm.modules"] = mod_modules
    sys.modules["mamba_ssm.modules.mamba_simple"] = mod_mamba_simple
    sys.modules["mamba_ssm.modules.block"] = mod_block
    sys.modules["mamba_ssm.ops"] = mod_ops
    sys.modules["mamba_ssm.ops.triton"] = mod_triton
    sys.modules["mamba_ssm.ops.triton.layernorm"] = mod_ln1
    sys.modules["mamba_ssm.ops.triton.layer_norm"] = mod_ln2
    print("[eval:hf] Registered pure-PyTorch `mamba_ssm` shim (chunked Hillis-Steele scan).", flush=True)


def _prepare_hf_config(repo_id: str, tok: Any, trust_remote_code: bool) -> Any:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(repo_id, trust_remote_code=trust_remote_code)
    if not hasattr(cfg, "pad_token_id") or cfg.pad_token_id is None:
        cfg.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    if not hasattr(cfg, "is_decoder"):
        cfg.is_decoder = False
    if not hasattr(cfg, "rope_theta"):
        cfg.rope_theta = 10000.0
    return cfg


def _hf_from_pretrained_safe(
    auto_cls: Any,
    auto_key: str,
    repo_id: str,
    cfg: Any,
    trust_remote_code: bool,
) -> Any:
    """Load HF remote-code model class safely even when custom config_class != AutoConfig class (e.g., DNABERT-2)."""
    try:
        return auto_cls.from_pretrained(repo_id, config=cfg, trust_remote_code=trust_remote_code)
    except ValueError as exc:
        msg = str(exc)
        if "`config_class`" in msg or "not consistent with the config class" in msg:
            auto_map = getattr(cfg, "auto_map", None) or {}
            if isinstance(auto_map, dict) and auto_key in auto_map:
                from transformers.dynamic_module_utils import get_class_from_dynamic_module

                model_cls = get_class_from_dynamic_module(auto_map[auto_key], repo_id)
                _patch_hf_cached_triton_modules()
                return model_cls.from_pretrained(repo_id, config=cfg, trust_remote_code=trust_remote_code)
        raise


def _load_hf_masked_or_causal_lm(
    repo_id: str,
    tok: Any,
    cfg: Any,
    trust_remote_code: bool,
) -> tuple[Any, bool]:
    """Load MaskedLM (or CausalLM if MaskedLM is unsupported) safely with Triton + Mamba patches."""
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

    is_causal = False
    model = None
    if tok.mask_token_id is not None:
        try:
            model = _hf_from_pretrained_safe(AutoModelForMaskedLM, "AutoModelForMaskedLM", repo_id, cfg, trust_remote_code)
        except ValueError:
            model = None
    if model is None:
        model = _hf_from_pretrained_safe(AutoModelForCausalLM, "AutoModelForCausalLM", repo_id, cfg, trust_remote_code)
        is_causal = True
    _patch_hf_cached_triton_modules()
    return model, is_causal


def _load_hf_backbone_model(repo_id: str, tok: Any, trust_remote_code: bool) -> Any:
    """Load HF encoder backbone cleanly (uses AutoModelForMaskedLM.base_model when AutoModel is absent from auto_map)."""
    from transformers import AutoModel, AutoModelForMaskedLM

    _ensure_hf_mamba_shim()
    _patch_hf_cached_triton_modules()
    cfg = _prepare_hf_config(repo_id, tok, trust_remote_code)
    auto_map = getattr(cfg, "auto_map", None) or {}
    if isinstance(auto_map, dict) and "AutoModel" not in auto_map and "AutoModelForMaskedLM" in auto_map:
        lm = _hf_from_pretrained_safe(AutoModelForMaskedLM, "AutoModelForMaskedLM", repo_id, cfg, trust_remote_code)
        _patch_hf_cached_triton_modules()
        return getattr(lm, "base_model", lm)
    enc = _hf_from_pretrained_safe(AutoModel, "AutoModel", repo_id, cfg, trust_remote_code)
    _patch_hf_cached_triton_modules()
    return enc


def _hf_resolve_max_tokens(tok: Any, cfg: Any) -> int | None:
    """Return effective max token length across tokenizer and model config (None if unbounded)."""
    candidates: list[int] = []
    # ALiBi models (e.g., DNABERT-2) set max_position_embeddings=512 only for BertConfig compat;
    # they extrapolate beyond 512 without absolute positional embedding tables.
    uses_alibi = hasattr(cfg, "alibi_starting_size")
    raw_fields = [getattr(tok, "model_max_length", None), getattr(cfg, "max_seq_len", None)]
    if not uses_alibi:
        raw_fields.append(getattr(cfg, "max_position_embeddings", None))
    for raw in raw_fields:
        if isinstance(raw, int) and 0 < raw < 1_000_000:
            candidates.append(raw)
    return min(candidates) if candidates else None


def _hf_pool_hidden(hidden: Any, attention_mask: Any | None = None) -> Any:
    if attention_mask is not None:
        m = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    return hidden.mean(dim=1)


def _hf_tokenize_batch(
    tok: Any,
    seqs: Sequence[str],
    max_len: int | None = None,
) -> tuple[Any, Any]:
    trunc_seqs = [s[:max_len] if max_len else s for s in seqs]
    tok_max = getattr(tok, "model_max_length", None)
    if isinstance(tok_max, int) and (tok_max <= 0 or tok_max > 1_000_000):
        tok_max = None
    enc_kwargs: dict[str, Any] = {"padding": True, "truncation": tok_max is not None, "return_tensors": "pt"}
    if tok_max is not None:
        enc_kwargs["max_length"] = tok_max
    enc = tok(trunc_seqs, **enc_kwargs)
    ids = enc["input_ids"]
    mask = enc.get("attention_mask")
    if mask is None:
        pad_id = tok.pad_token_id
        mask = (ids != pad_id).long() if pad_id is not None else ids.new_ones(ids.shape)
    return ids, mask


def extract_hf_pooled_embeddings(
    encoder: Any,
    tok: Any,
    sequences: Sequence[str],
    batch_size: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    max_len: int | None = None,
) -> Any:
    """Extract mean-pooled frozen embeddings from a HuggingFace DNA backbone with zero-pad bucketing."""
    import torch

    encoder.eval()
    n = len(sequences)
    if n == 0:
        hidden_sz = getattr(encoder.config, "hidden_size", getattr(encoder.config, "d_model", 1))
        return torch.empty((0, int(hidden_sz)), dtype=torch.float32)

    out_tensor: Any = None
    index_batches = iter_equal_length_index_batches(sequences, batch_size, max_len=max_len)
    with torch.no_grad():
        for idx_batch in index_batches:
            b_seqs = [sequences[i] for i in idx_batch]
            ids, mask = _hf_tokenize_batch(tok, b_seqs, max_len=max_len)
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                hidden = _hf_forward_hidden(encoder, ids, mask)
                pooled = _hf_fold_and_pool_hidden(encoder, hidden, mask)
            pooled_cpu = pooled.float().cpu()
            if out_tensor is None:
                out_tensor = torch.empty((n, pooled_cpu.shape[1]), dtype=torch.float32)
            for local_i, orig_i in enumerate(idx_batch):
                out_tensor[orig_i] = pooled_cpu[local_i]
    return out_tensor


def run_hf_finetune_seed(
    repo_id: str,
    tok: Any,
    train_seqs: Sequence[str],
    train_lbls: Sequence[int],
    val_seqs: Sequence[str],
    val_lbls: Sequence[int],
    test_seqs: Sequence[str],
    test_lbls: Sequence[int],
    num_labels: int,
    seed: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    max_len: int | None = None,
    select_metric: str = "mcc",
    measure_rc_flip: bool = True,
    max_tokens_per_microbatch: int = 32768,
    trust_remote_code: bool = True,
    task_label: str = "",
) -> dict[str, Any]:
    """Full fine-tuning of a published HuggingFace DNA backbone with identical classifier head & RC check."""
    import gc
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    class _HFSeqClassifier(nn.Module):
        def __init__(self, enc: nn.Module, d_in: int, n_cls: int) -> None:
            super().__init__()
            self.encoder = enc
            self.classifier = nn.Sequential(
                nn.Linear(d_in, d_in),
                nn.GELU(),
                nn.Linear(d_in, n_cls),
            )

        def forward(self, input_ids: Any, attention_mask: Any, labels: Any = None) -> dict[str, Any]:
            h = _hf_forward_hidden(self.encoder, input_ids, attention_mask)
            pooled = _hf_fold_and_pool_hidden(self.encoder, h, attention_mask)
            logits = self.classifier(pooled)
            out: dict[str, Any] = {"logits": logits}
            if labels is not None:
                out["loss"] = F.cross_entropy(logits.float(), labels)
            return out

    _set_seed_torch(seed)
    model = None
    optimizer = None
    scaler = None
    try:
        enc = _load_hf_backbone_model(repo_id, tok, trust_remote_code)
        raw_d = int(getattr(enc.config, "hidden_size", getattr(enc.config, "d_model", 768)))
        d_in = int(getattr(enc.config, "d_model", raw_d)) if getattr(enc.config, "rcps", False) else raw_d
        model = _HFSeqClassifier(enc, d_in, num_labels).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        use_scaler = device.type == "cuda" and use_amp and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        max_seq_obs = max((min(len(s), max_len) if max_len else len(s) for s in train_seqs), default=1)
        raw_micro = max(1, min(batch_size, max_tokens_per_microbatch // max(1, max_seq_obs)))
        n_accum = math.ceil(batch_size / raw_micro)
        micro_bs = math.ceil(batch_size / n_accum)
        steps_per_epoch = max(1, math.ceil(len(train_seqs) / batch_size))
        total_steps = epochs * steps_per_epoch
        warmup_steps = max(1, int(0.1 * total_steps))

        def _lr_scale(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        def _predict(seqs: Sequence[str]) -> tuple[list[int], list[list[float]]]:
            model.eval()
            n = len(seqs)
            preds: list[int] = [0] * n
            probs: list[list[float]] = [[] for _ in range(n)]
            pred_bs = max(1, min(batch_size, (max_tokens_per_microbatch * 2) // max(1, max_seq_obs)))
            index_batches = iter_equal_length_index_batches(seqs, pred_bs, max_len=max_len)
            with torch.no_grad():
                for idx_batch in index_batches:
                    b_seqs = [seqs[j] for j in idx_batch]
                    ids, mask = _hf_tokenize_batch(tok, b_seqs, max_len=max_len)
                    ids = ids.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        logits = model(ids, mask)["logits"]
                    p_list = F.softmax(logits.float(), dim=-1).cpu().tolist()
                    pred_list = logits.argmax(dim=-1).cpu().tolist()
                    for local_i, orig_i in enumerate(idx_batch):
                        probs[orig_i] = p_list[local_i]
                        preds[orig_i] = int(pred_list[local_i])
            return preds, probs

        best_score = -1e9
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = 0
        global_step = 0
        rng = random.Random(seed)
        order = list(range(len(train_seqs)))

        for epoch in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                batch_idx = order[i : i + batch_size]
                cur_lr = lr * _lr_scale(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.zero_grad(set_to_none=True)
                n_batch = len(batch_idx)
                for m_start in range(0, n_batch, micro_bs):
                    sub_idx = batch_idx[m_start : m_start + micro_bs]
                    weight = len(sub_idx) / n_batch
                    b_seqs = [train_seqs[j] for j in sub_idx]
                    b_lbls = torch.tensor([train_lbls[j] for j in sub_idx], dtype=torch.long, device=device)
                    ids, mask = _hf_tokenize_batch(tok, b_seqs, max_len=max_len)
                    ids = ids.to(device, non_blocking=True)
                    mask = mask.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        loss = model(ids, mask, labels=b_lbls)["loss"] * weight
                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                global_step += 1

            val_preds, val_probs = _predict(val_seqs)
            val_m = compute_classification_metrics(val_lbls, val_preds, val_probs)
            score = val_m.get(select_metric, val_m["mcc"])
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[eval:hf_ft] {task_label} seed={seed} ep={epoch}/{epochs} "
                f"val_{select_metric}={score:.4f} (micro_bs={micro_bs}, {time.time() - ep_t0:.1f}s)",
                flush=True,
            )

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        test_preds, test_probs = _predict(test_seqs)
        test_m = compute_classification_metrics(test_lbls, test_preds, test_probs)
        if measure_rc_flip:
            test_seqs_rc = truncate_and_reverse_complement(test_seqs, max_len=max_len)
            rc_preds, rc_probs = _predict(test_seqs_rc)
            test_m.update(compute_rc_consistency(test_preds, rc_preds, test_probs, rc_probs))
        return {
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_score": round(best_score, 6),
            "test_metrics": test_m,
        }
    finally:
        del model, optimizer, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluate_hf_classification_suite(
    suite_name: str,
    tasks: list[str],
    loader_fn: Any,
    repo_id: str,
    args: argparse.Namespace,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    on_task_complete: Any = None,
    initial_task_reports: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run linear_probe / finetune / both on a published HuggingFace DNA foundation model."""
    import gc
    import torch
    from transformers import AutoModel

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    select_metric = "mcc" if suite_name in ("nt18", "nt3") else "accuracy"
    tok = _load_hf_tokenizer(repo_id, trust_remote_code=args.hf_trust_remote_code)

    encoder = None
    if args.mode in ("linear_probe", "both"):
        encoder = _load_hf_backbone_model(repo_id, tok, args.hf_trust_remote_code)

    task_reports: dict[str, Any] = dict(initial_task_reports or {})
    for task in tasks:
        if _task_entry_complete(task_reports.get(task), args.mode, expected_seeds=seeds):
            print(f"[eval:hf:{suite_name}] Resuming: skipping completed '{task}'", flush=True)
            continue
        prev_entry = task_reports.get(task) if isinstance(task_reports.get(task), dict) else {}
        prev_elapsed = float(prev_entry.get("elapsed_sec", 0.0) or 0.0)
        t0 = time.time()
        print(f"[eval:hf:{suite_name}] Loading task '{task}' for {repo_id}...", flush=True)
        train_all_s, train_all_y, test_s, test_y = loader_fn(
            task,
            max_train_samples=args.max_train_samples,
            max_test_samples=args.max_test_samples,
            seed=seeds[0],
        )
        uniq = sorted(set(train_all_y) | set(test_y))
        remap = {v: i for i, v in enumerate(uniq)}
        train_all_y = [remap[v] for v in train_all_y]
        test_y = [remap[v] for v in test_y]
        num_labels = len(uniq)
        max_obs = max(max((len(s) for s in train_all_s), default=0), max((len(s) for s in test_s), default=0))
        eff_max = min(max_obs, args.max_seq_len) if args.max_seq_len else max_obs

        entry: dict[str, Any] = {
            "num_labels": num_labels,
            "n_train_total": len(train_all_s),
            "n_test": len(test_s),
            "max_seq_len_obs": eff_max,
        }

        if args.mode in ("linear_probe", "both"):
            if _mode_entry_complete(prev_entry.get("linear_probe"), expected_seeds=seeds):
                entry["linear_probe"] = prev_entry["linear_probe"]
                print(f"[eval:hf:{suite_name}:lp] Resuming: keeping completed linear_probe for '{task}'", flush=True)
            else:
                assert encoder is not None
                encoder = encoder.to(device)
                encoder.eval()
                eff_emb_bs = max(1, min(args.embed_batch_size, (args.ft_max_tokens_per_batch * 2) // max(1, eff_max)))
                x_train_all = extract_hf_pooled_embeddings(
                    encoder, tok, train_all_s, eff_emb_bs, device, use_amp, amp_dtype, max_len=args.max_seq_len
                )
                x_test = extract_hf_pooled_embeddings(
                    encoder, tok, test_s, eff_emb_bs, device, use_amp, amp_dtype, max_len=args.max_seq_len
                )
                x_test_rc = None
                if not args.no_rc_check:
                    test_s_rc = truncate_and_reverse_complement(test_s, max_len=args.max_seq_len)
                    x_test_rc = extract_hf_pooled_embeddings(
                        encoder, tok, test_s_rc, eff_emb_bs, device, use_amp, amp_dtype, max_len=args.max_seq_len
                    )
                encoder = encoder.cpu()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                lp_runs = []
                for seed in seeds:
                    idxs = list(range(len(train_all_s)))
                    tr_idx_str, tr_y, va_idx_str, va_y = stratified_train_val_split(
                        [str(i) for i in idxs], train_all_y, val_ratio=args.val_ratio, seed=seed
                    )
                    tr_idx = [int(i) for i in tr_idx_str]
                    va_idx = [int(i) for i in va_idx_str]
                    res = run_linear_probe_seed(
                        x_train_all[tr_idx],
                        tr_y,
                        x_train_all[va_idx],
                        va_y,
                        x_test,
                        test_y,
                        num_labels=num_labels,
                        seed=seed,
                        device=device,
                        epochs=args.probe_epochs,
                        batch_size=args.probe_batch_size,
                        lr=args.probe_lr,
                        weight_decay=args.weight_decay,
                        select_metric=select_metric,
                        x_test_rc=x_test_rc,
                    )
                    lp_runs.append(res)
                entry["linear_probe"] = {
                    "runs": lp_runs,
                    "summary": summarize_seed_metrics([r["test_metrics"] for r in lp_runs]),
                }
                print(
                    f"[eval:hf:{suite_name}:lp] '{task}' mcc={entry['linear_probe']['summary'].get('mcc', {}).get('mean')} "
                    f"rc_flip={entry['linear_probe']['summary'].get('rc_flip_rate', {}).get('mean')}",
                    flush=True,
                )
                if args.mode == "both" and on_task_complete is not None:
                    entry["elapsed_sec"] = round(prev_elapsed + (time.time() - t0), 2)
                    task_reports[task] = entry
                    on_task_complete(suite_name, task_reports)

        if args.mode in ("finetune", "both"):
            ft_runs_by_seed = _extract_resumed_seed_runs(prev_entry, "finetune", seeds)
            for seed in seeds:
                if seed in ft_runs_by_seed:
                    print(f"[eval:hf:{suite_name}:ft] Resuming '{task}': skipping completed seed={seed}", flush=True)
                    continue
                tr_s, tr_y, va_s, va_y = stratified_train_val_split(
                    train_all_s, train_all_y, val_ratio=args.val_ratio, seed=seed
                )
                res = run_hf_finetune_seed(
                    repo_id=repo_id,
                    tok=tok,
                    train_seqs=tr_s,
                    train_lbls=tr_y,
                    val_seqs=va_s,
                    val_lbls=va_y,
                    test_seqs=test_s,
                    test_lbls=test_y,
                    num_labels=num_labels,
                    seed=seed,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    epochs=args.ft_epochs,
                    batch_size=args.ft_batch_size,
                    lr=args.ft_lr,
                    weight_decay=args.weight_decay,
                    grad_clip=args.grad_clip,
                    max_len=args.max_seq_len,
                    select_metric=select_metric,
                    measure_rc_flip=not args.no_rc_check,
                    max_tokens_per_microbatch=args.ft_max_tokens_per_batch,
                    trust_remote_code=args.hf_trust_remote_code,
                    task_label=f"hf:{suite_name}:{task}",
                )
                ft_runs_by_seed[seed] = res
                ordered_ft_runs = [ft_runs_by_seed[s] for s in seeds if s in ft_runs_by_seed]
                all_seeds_done = all(s in ft_runs_by_seed for s in seeds)
                ft_payload: dict[str, Any] = {
                    "runs": ordered_ft_runs,
                    "summary": summarize_seed_metrics([r["test_metrics"] for r in ordered_ft_runs]),
                }
                if not all_seeds_done:
                    ft_payload["partial"] = True
                entry["finetune"] = ft_payload
                entry["elapsed_sec"] = round(prev_elapsed + (time.time() - t0), 2)
                task_reports[task] = entry
                if on_task_complete is not None:
                    on_task_complete(suite_name, task_reports)
            if "finetune" not in entry and ft_runs_by_seed:
                ordered_ft_runs = [ft_runs_by_seed[s] for s in seeds if s in ft_runs_by_seed]
                entry["finetune"] = {
                    "runs": ordered_ft_runs,
                    "summary": summarize_seed_metrics([r["test_metrics"] for r in ordered_ft_runs]),
                }

        entry["elapsed_sec"] = round(prev_elapsed + (time.time() - t0), 2)
        task_reports[task] = entry
        print(f"[eval:hf:{suite_name}] Finished '{task}' in {entry['elapsed_sec']}s", flush=True)
        if on_task_complete is not None:
            on_task_complete(suite_name, task_reports)

    aggregate: dict[str, Any] = {}
    for mode_key in ("linear_probe", "finetune"):
        if not any(mode_key in v for v in task_reports.values()):
            continue
        agg_mode: dict[str, float] = {}
        for metric_name in ("mcc", "macro_f1", "accuracy", "auroc", "rc_flip_rate"):
            vals = [
                v[mode_key]["summary"][metric_name]["mean"]
                for v in task_reports.values()
                if mode_key in v and metric_name in v[mode_key]["summary"]
            ]
            if vals:
                agg_mode[f"avg_{metric_name}"] = round(sum(vals) / len(vals), 6)
        prob_diffs = [
            v[mode_key]["summary"]["rc_prob_max_abs_diff"]["max"]
            for v in task_reports.values()
            if mode_key in v and "rc_prob_max_abs_diff" in v[mode_key]["summary"]
        ]
        if prob_diffs:
            agg_mode["max_rc_prob_abs_diff"] = round(max(prob_diffs), 8)
        aggregate[mode_key] = agg_mode
    return {"tasks": task_reports, "aggregate": aggregate}


def evaluate_hf_vep_suite(
    repo_id: str,
    args: argparse.Namespace,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
) -> dict[str, Any]:
    """Zero-shot VEP LLR for published HF DNA models (supports both Masked LM and Causal LM)."""
    import gc
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

    tok = _load_hf_tokenizer(repo_id, trust_remote_code=args.hf_trust_remote_code)
    _ensure_hf_mamba_shim()
    _patch_hf_cached_triton_modules()
    cfg = _prepare_hf_config(repo_id, tok, args.hf_trust_remote_code)
    model, is_causal = _load_hf_masked_or_causal_lm(repo_id, tok, cfg, args.hf_trust_remote_code)
    model = model.to(device)
    model.eval()

    max_model_tokens = _hf_resolve_max_tokens(tok, getattr(model, "config", None))
    lengths = [int(x.strip()) for x in args.vep_lengths.split(",") if x.strip()]
    max_len = max(lengths)

    vep_tasks: list[tuple[str, list[dict[str, Any]]]] = []
    if args.vep_vcf and args.vep_fasta:
        variants = load_clinvar_vcf_variants(
            args.vep_vcf, args.vep_fasta, max_context_len=max_len, max_samples=args.vep_max_samples or 1000, seed=42
        )
        vep_tasks.append(("clinvar_vcf", variants))
    else:
        for tname in [t.strip() for t in args.vep_tasks.split(",") if t.strip()]:
            if tname == "splice_donor_pos_ctrl":
                variants = load_splice_donor_positive_control(
                    max_samples=args.vep_max_samples or 200, seed=42
                )
            else:
                variants = load_vep_hf_variants(tname, sequence_length=max_len, max_samples=args.vep_max_samples, seed=42)
            vep_tasks.append((tname, variants))

    class _ContextLimitExceeded(RuntimeError):
        pass

    def _score_pair_llr(ref_win: str, alt_win: str) -> float | None:
        r_ids = tok.encode(ref_win, add_special_tokens=True)
        a_ids = tok.encode(alt_win, add_special_tokens=True)
        if max_model_tokens is not None:
            if len(r_ids) > max_model_tokens or len(a_ids) > max_model_tokens:
                raise _ContextLimitExceeded(
                    f"Sequence token length ({max(len(r_ids), len(a_ids))}) exceeds max context ({max_model_tokens})"
                )
        if is_causal:
            def _seq_ll(ids_list: list[int]) -> float:
                inp = torch.tensor([ids_list], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = _hf_extract_logits(model(input_ids=inp))  # [1, T, V]
                logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
                tgt = inp[0, 1:]
                return float(logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
            return _seq_ll(a_ids) - _seq_ll(r_ids)

        r_span, a_span = find_differing_token_spans(r_ids, a_ids)
        if not r_span and not a_span:
            return None
        mask_id = int(tok.mask_token_id)

        def _make_masked(ids_list: list[int], span: list[int]) -> list[int]:
            masked = list(ids_list)
            for p in span:
                masked[p] = mask_id
            return masked

        r_masked = _make_masked(r_ids, r_span)
        a_masked = _make_masked(a_ids, a_span)
        if r_masked == a_masked:
            inp = torch.tensor([a_masked], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = _hf_extract_logits(model(input_ids=inp))
            logp = F.log_softmax(logits[0].float(), dim=-1)
            ll_a = sum(float(logp[p, a_ids[p]].item()) for p in a_span)
            ll_r = sum(float(logp[p, r_ids[p]].item()) for p in r_span)
            return ll_a - ll_r

        def _masked_span_ll(masked_ids: list[int], orig_ids: list[int], span: list[int]) -> float:
            if not span:
                return 0.0
            inp = torch.tensor([masked_ids], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = _hf_extract_logits(model(input_ids=inp))
            logp = F.log_softmax(logits[0].float(), dim=-1)
            return sum(float(logp[p, orig_ids[p]].item()) for p in span)

        return _masked_span_ll(a_masked, a_ids, a_span) - _masked_span_ll(r_masked, r_ids, r_span)

    def _run_batched_mlm_vep(pairs: list[tuple[str, str, int]], ctx_len: int) -> tuple[list[int], list[float], list[float]]:
        """Equal-length batched MaskedLM VEP with deduplicated shared-mask forward passes & OOM backoff."""
        mask_id = int(tok.mask_token_id)
        shared_items: list[tuple[int, bool, list[int], list[int], list[int], list[int], list[int]]] = []
        valid_records: list[tuple[int, int]] = []  # (record_idx, label)
        fallback_scores: dict[tuple[int, bool], float] = {}
        rc_limit = 0 if args.no_rc_check else int(args.rc_check_vep_max)

        def _prep_pair(rec_idx: int, is_rc: bool, ref_s: str, alt_s: str) -> bool:
            r_ids = tok.encode(ref_s, add_special_tokens=True)
            a_ids = tok.encode(alt_s, add_special_tokens=True)
            if max_model_tokens is not None and (len(r_ids) > max_model_tokens or len(a_ids) > max_model_tokens):
                raise _ContextLimitExceeded(
                    f"Sequence token length ({max(len(r_ids), len(a_ids))}) exceeds max context ({max_model_tokens})"
                )
            r_span, a_span = find_differing_token_spans(r_ids, a_ids)
            if not r_span and not a_span:
                return False
            r_masked = list(r_ids)
            for p in r_span:
                r_masked[p] = mask_id
            a_masked = list(a_ids)
            for p in a_span:
                a_masked[p] = mask_id
            if r_masked == a_masked:
                shared_items.append((
                    rec_idx,
                    is_rc,
                    a_masked,
                    r_span,
                    [r_ids[p] for p in r_span],
                    a_span,
                    [a_ids[p] for p in a_span],
                ))
            else:
                val = _score_pair_llr(ref_s, alt_s)
                if val is None:
                    return False
                fallback_scores[(rec_idx, is_rc)] = val
            return True

        rc_done = 0
        for ref_w, alt_w, lbl in pairs:
            rec_idx = len(valid_records)
            if not _prep_pair(rec_idx, False, ref_w, alt_w):
                continue
            valid_records.append((rec_idx, lbl))
            if rc_done < rc_limit:
                _prep_pair(rec_idx, True, reverse_complement_str(ref_w), reverse_complement_str(alt_w))
                rc_done += 1

        # Group shared-mask items by exact token length (no padding needed)
        by_len: dict[int, list[int]] = {}
        for item_i, item in enumerate(shared_items):
            by_len.setdefault(len(item[2]), []).append(item_i)

        cur_bs = max(1, min(16, (int(args.vep_batch_size) * 16384) // max(1, ctx_len)))
        shared_scores: dict[tuple[int, bool], float] = {}
        for _seq_len, idxs in by_len.items():
            pos = 0
            while pos < len(idxs):
                step = min(cur_bs, len(idxs) - pos)
                sub = idxs[pos : pos + step]
                inp = torch.tensor([shared_items[k][2] for k in sub], dtype=torch.long, device=device)
                try:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        logits = _hf_extract_logits(model(input_ids=inp))
                    logp = F.log_softmax(logits.float(), dim=-1)
                    for row_i, item_k in enumerate(sub):
                        rec_idx, is_rc, _, r_sp, r_tk, a_sp, a_tk = shared_items[item_k]
                        ll_a = sum(float(logp[row_i, p, t].item()) for p, t in zip(a_sp, a_tk))
                        ll_r = sum(float(logp[row_i, p, t].item()) for p, t in zip(r_sp, r_tk))
                        shared_scores[(rec_idx, is_rc)] = ll_a - ll_r
                    pos += step
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and step > 1:
                        del inp
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        gc.collect()
                        cur_bs = max(1, step // 2)
                        continue
                    raise

        all_scores = {**fallback_scores, **shared_scores}
        out_labels: list[int] = []
        out_llrs: list[float] = []
        out_rc_diffs: list[float] = []
        for rec_idx, lbl in valid_records:
            if (rec_idx, False) not in all_scores:
                continue
            llr = all_scores[(rec_idx, False)]
            out_llrs.append(llr)
            out_labels.append(lbl)
            if (rec_idx, True) in all_scores:
                out_rc_diffs.append(abs(llr - all_scores[(rec_idx, True)]))
        return out_labels, out_llrs, out_rc_diffs

    results: dict[str, Any] = {
        "hf_baseline": repo_id,
        "scoring_mode": "causal_lm" if is_causal else "masked_lm",
        "max_model_tokens": max_model_tokens,
        "lengths": lengths,
        "tasks": {},
    }
    for tname, variants in vep_tasks:
        task_out: dict[str, Any] = {"n_variants_loaded": len(variants), "by_context_len": {}}
        for ctx_len in lengths:
            t0 = time.time()
            labels: list[int] = []
            llrs: list[float] = []
            rc_diffs_abs: list[float] = []
            oom_hit = False
            exceeds_max_len = False
            oom_msg = ""
            try:
                with torch.no_grad():
                    if not is_causal:
                        pairs: list[tuple[str, str, int]] = []
                        for v in variants:
                            ref_w, alt_w, diffs = center_crop_variant_pair(v["ref_seq"], v["alt_seq"], ctx_len)
                            if diffs:
                                pairs.append((ref_w, alt_w, int(v["label"])))
                        labels, llrs, rc_diffs_abs = _run_batched_mlm_vep(pairs, ctx_len)
                    else:
                        for v in variants:
                            ref_w, alt_w, diffs = center_crop_variant_pair(v["ref_seq"], v["alt_seq"], ctx_len)
                            if not diffs:
                                continue
                            llr = _score_pair_llr(ref_w, alt_w)
                            if llr is None:
                                continue
                            llrs.append(llr)
                            labels.append(int(v["label"]))
                            if not args.no_rc_check and len(rc_diffs_abs) < args.rc_check_vep_max:
                                llr_rc = _score_pair_llr(reverse_complement_str(ref_w), reverse_complement_str(alt_w))
                                if llr_rc is not None:
                                    rc_diffs_abs.append(abs(llr - llr_rc))
            except _ContextLimitExceeded as exc:
                oom_hit = True
                exceeds_max_len = True
                oom_msg = str(exc)
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "out of memory" in msg or "exceeds" in msg or "index out of range" in msg:
                    oom_hit = True
                    exceeds_max_len = ("exceeds" in msg or "index out of range" in msg)
                    oom_msg = str(exc).splitlines()[0]
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                else:
                    raise

            if oom_hit:
                task_out["by_context_len"][str(ctx_len)] = {
                    "oom": True,
                    "exceeds_max_len": exceeds_max_len,
                    "error": oom_msg,
                }
                continue

            rc_stats_hf = {
                "rc_checked_n": len(rc_diffs_abs),
                "rc_llr_max_abs_diff": round(max(rc_diffs_abs), 8) if rc_diffs_abs else 0.0,
                "rc_llr_mean_abs_diff": round(sum(rc_diffs_abs) / max(1, len(rc_diffs_abs)), 8) if rc_diffs_abs else 0.0,
            }
            task_out["by_context_len"][str(ctx_len)] = _summarize_vep_context_metrics(
                tname, labels, llrs, rc_stats_hf, time.time() - t0
            )
            print(
                f"[eval:hf:vep] {repo_id} {tname} ctx={ctx_len} n={len(labels)} "
                f"auroc={task_out['by_context_len'][str(ctx_len)]['auroc']:.4f}",
                flush=True,
            )
        results["tasks"][tname] = task_out
    return results


# ---------------------------------------------------------------------------
# Pure-Python Dry-Run Verification (0 GPU, 0 Torch, 0 Fake Logs)
# ---------------------------------------------------------------------------

def run_dry_run_checks() -> None:
    """Verify suite definitions, exact metrics, stratified split, and VEP windowing in pure Python."""
    assert len(NT18_TASKS) == 18, f"Expected 18 NT tasks, got {len(NT18_TASKS)}"
    assert len(NT3_TASKS) == 3, f"Expected 3 NT pilot tasks, got {len(NT3_TASKS)}"
    assert set(NT3_TASKS).issubset(set(NT18_TASKS))
    assert len(GB8_TASKS) == 8, f"Expected 8 GB tasks, got {len(GB8_TASKS)}"

    # Binary metrics sanity
    y_true = [0, 0, 1, 1, 1, 0]
    y_pred = [0, 0, 1, 1, 0, 0]
    y_prob = [[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8], [0.6, 0.4], [0.7, 0.3]]
    m = compute_classification_metrics(y_true, y_pred, y_prob)
    assert abs(m["accuracy"] - (5 / 6)) < 1e-6
    assert abs(m["mcc"] - (1.0 / math.sqrt(2.0))) < 1e-5
    assert abs(m["auroc"] - 1.0) < 1e-6
    assert abs(m["auprc"] - 1.0) < 1e-6

    # Multiclass metrics sanity (3-class like splice_sites_all / enhancers_types)
    yt3 = [0, 0, 1, 1, 2, 2]
    yp3 = [0, 0, 1, 2, 2, 2]
    pr3 = [
        [0.9, 0.05, 0.05],
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.3, 0.6],
        [0.05, 0.05, 0.9],
        [0.05, 0.15, 0.8],
    ]
    m3 = compute_classification_metrics(yt3, yp3, pr3)
    assert 0.7 < m3["mcc"] < 0.85
    assert 0.9 < m3["auroc"] <= 1.0

    # Zero-leakage stratified split sanity
    seqs = [f"ACGT_{i}" for i in range(100)]
    lbls = [0] * 60 + [1] * 40
    tr_s, tr_y, va_s, va_y = stratified_train_val_split(seqs, lbls, val_ratio=0.1, seed=42)
    assert len(set(tr_s) & set(va_s)) == 0, "Data leakage between train and val splits!"
    assert len(tr_s) == 90 and len(va_s) == 10
    assert va_y.count(0) == 6 and va_y.count(1) == 4

    # VEP center crop + leak-free masking sanity
    ref = "A" * 50 + "C" + "T" * 50
    alt = "A" * 50 + "G" + "T" * 50
    rw, aw, diffs = center_crop_variant_pair(ref, alt, context_len=64)
    assert len(rw) == 64 and len(aw) == 64 and diffs == [32]
    assert rw[32] == "C" and aw[32] == "G"
    tok = DNATokenizer()
    masked = tok.encode(rw)
    masked[32] = MASK_ID
    l6, r6 = tok.extract_symmetric_kmer_ids(masked, 6)
    # Any 6-mer window overlapping masked index 32 MUST map to UNK_KMER_ID=0
    assert l6[32] == 0 and r6[32] == 0 and l6[31] == 0 and r6[31] == 0

    # Seed aggregation + 95% CI sanity
    agg = summarize_seed_metrics([{"mcc": 0.70}, {"mcc": 0.72}, {"mcc": 0.74}])
    assert abs(agg["mcc"]["mean"] - 0.72) < 1e-6 and agg["mcc"]["n_seeds"] == 3
    assert agg["mcc"]["ci95_low"] < 0.72 < agg["mcc"]["ci95_high"]

    # Truncate-before-RC and zero-padding equal-length bucketing sanity
    var_seqs = ["ACGTAA", "GGG", "TTTTCC", "AAA", "ACGTGGGG"]
    rc_trunc = truncate_and_reverse_complement(var_seqs, max_len=4)
    assert rc_trunc[0] == reverse_complement_str("ACGT") and rc_trunc[4] == reverse_complement_str("ACGT")
    eq_batches = iter_equal_length_index_batches(var_seqs, batch_size=2, max_len=6)
    flat_idxs = [i for b in eq_batches for i in b]
    assert sorted(flat_idxs) == list(range(len(var_seqs)))
    for b in eq_batches:
        lens = {min(len(var_seqs[i]), 6) for i in b}
        assert len(lens) == 1, f"Non-uniform length batch: {b}"

    # RC-flip consistency sanity
    rc_ok = compute_rc_consistency([0, 1, 1, 0], [0, 1, 1, 0], [[0.8, 0.2]] * 4, [[0.8, 0.2]] * 4)
    assert rc_ok["rc_flip_rate"] == 0.0 and rc_ok["rc_prob_max_abs_diff"] == 0.0
    rc_flip = compute_rc_consistency([0, 1, 1, 0], [0, 0, 1, 0], [[0.8, 0.2], [0.4, 0.6], [0.2, 0.8], [0.9, 0.1]], [[0.8, 0.2], [0.6, 0.4], [0.2, 0.8], [0.9, 0.1]])
    assert abs(rc_flip["rc_flip_rate"] - 0.25) < 1e-6 and abs(rc_flip["rc_prob_max_abs_diff"] - 0.2) < 1e-6

    # Paired bootstrap & exact DP Wilcoxon sanity (n=8 untied all-positive -> exact two-sided p = 2 / 2^8 = 1/128)
    sa = [0.81, 0.82, 0.79, 0.85, 0.90, 0.77, 0.88, 0.86]
    sb = [0.75, 0.78, 0.76, 0.80, 0.83, 0.755, 0.80, 0.77]
    boot = paired_bootstrap_test(sa, sb, n_boot=2000, seed=42)
    wilc = wilcoxon_signed_rank_test(sa, sb)
    assert boot["ci95_low"] > 0.0 and boot["n_wins"] == 8
    assert wilc["method"] == "exact_dp" and abs(wilc["p_two_sided"] - (2.0 / 256.0)) < 1e-8
    # Tied differences fallback to tie-corrected normal approx
    wilc_tied = wilcoxon_signed_rank_test([0.8, 0.8, 0.8, 0.8, 0.8, 0.8], [0.7, 0.7, 0.7, 0.7, 0.7, 0.7])
    assert wilc_tied["method"] == "normal_approx" and wilc_tied["p_two_sided"] < 0.05

    # End-to-end report comparison sanity
    fake_a = {"name": "cand", "suites": {"nt3": {"tasks": {t: {"finetune": {"summary": {"mcc": {"mean": v}}, "runs": []}} for t, v in zip(NT3_TASKS, [0.82, 0.78, 0.91])}}}}
    fake_b = {"name": "base", "suites": {"nt3": {"tasks": {t: {"finetune": {"summary": {"mcc": {"mean": v}}, "runs": []}} for t, v in zip(NT3_TASKS, [0.76, 0.74, 0.86])}}}}
    cmp = compare_eval_reports(fake_a, fake_b, suite="nt3", mode="finetune", metric="mcc", n_boot=1000, seed=42)
    assert cmp["n_common_tasks"] == 3 and cmp["paired_bootstrap"]["mean_diff"] > 0.04

    # External HF SOTA baseline alias & token-span diff sanity
    assert resolve_hf_baseline_id("nt-v2-50m") == "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
    assert resolve_hf_baseline_id("dnabert2") == "zhihan1996/DNABERT-2-117M"
    assert resolve_hf_baseline_id("caduceus-ps") == "kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16"
    assert resolve_hf_baseline_id("hyenadna-small-32k") == "LongSafari/hyenadna-small-32k-seqlen-hf"
    assert resolve_hf_baseline_id("custom/dna-model") == "custom/dna-model"
    assert find_differing_token_spans([1, 2, 3, 4], [1, 9, 3, 4]) == ([1], [1])
    assert find_differing_token_spans([1, 2, 3, 4], [1, 8, 9, 4]) == ([1, 2], [1, 2])
    assert find_differing_token_spans([1, 2, 4], [1, 8, 9, 4]) == ([1], [1, 2])
    # Verify Caduceus-PS RCPS channel folding algebra & max token resolver
    h_fwd = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]
    h_rc = list(reversed(h_fwd))  # Caduceus-PS RC flips channel axis
    fold = lambda v: [0.5 * (a + b) for a, b in zip(v[: len(v) // 2], reversed(v[len(v) // 2 :]))]
    assert fold(h_fwd) == fold(h_rc)
    class _DummyObj:
        model_max_length = 100000000000
        max_position_embeddings = 2048
    class _DummyAlibiObj:
        model_max_length = 100000000000
        max_position_embeddings = 512
        alibi_starting_size = 512
    assert _hf_resolve_max_tokens(_DummyObj(), _DummyObj()) == 2048
    assert _hf_resolve_max_tokens(_DummyAlibiObj(), _DummyAlibiObj()) is None

    # Verify per-seed resume completeness checks & --no-grad-checkpoint helper
    class _DummyMod:
        def __init__(self) -> None:
            self.gradient_checkpointing = True
            self.cfg = type("_Cfg", (), {"gradient_checkpointing": True})()
        def set_gradient_checkpointing(self, enabled: bool) -> None:
            self.gradient_checkpointing = bool(enabled)
        def modules(self) -> list[Any]:
            return [self]

    dm = _DummyMod()
    _disable_grad_checkpointing(dm)
    assert dm.gradient_checkpointing is False and dm.cfg.gradient_checkpointing is False

    partial_entry = {
        "finetune": {
            "runs": [{"seed": 42, "test_metrics": {"mcc": 0.5}}],
            "summary": {"mcc": {"mean": 0.5}},
            "partial": True,
        }
    }
    full_entry = {
        "finetune": {
            "runs": [
                {"seed": 42, "test_metrics": {"mcc": 0.5}},
                {"seed": 43, "test_metrics": {"mcc": 0.6}},
            ],
            "summary": {"mcc": {"mean": 0.55}},
        }
    }
    assert not _task_entry_complete(partial_entry, "finetune", expected_seeds=[42, 43])
    assert _extract_resumed_seed_runs(partial_entry, "finetune", [42, 43]).keys() == {42}
    assert _task_entry_complete(full_entry, "finetune", expected_seeds=[42, 43])
    assert not _task_entry_complete(full_entry, "finetune", expected_seeds=[42, 43, 44])

    print(
        json.dumps(
            {
                "dry_run": "PASS",
                "suites": {
                    "nt3": len(NT3_TASKS),
                    "nt18": len(NT18_TASKS),
                    "gb8": len(GB8_TASKS),
                    "vep_lengths": VEP_DEFAULT_LENGTHS,
                },
                "binary_metrics_check": m,
                "multiclass_metrics_check": m3,
                "rc_consistency_check": rc_flip,
                "wilcoxon_exact_check": wilc,
                "bootstrap_check": boot,
            },
            indent=2,
        )
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate DeltaKmer checkpoints on NT-18, NT-3, GB-8, and Long-Range VEP."
    )
    parser.add_argument(
        "--suite",
        choices=["nt3", "nt18", "gb8", "vep", "mlm_test", "all"],
        default="nt3",
        help="Evaluation benchmark suite (nt3, nt18, gb8, vep, mlm_test, or all).",
    )
    parser.add_argument("--name", default="run", help="Run identifier for output experiments/logs/eval_<name>.json")
    parser.add_argument("--ckpt", default=None, help="Local path to DeltaKmer .pt checkpoint")
    parser.add_argument(
        "--hf-remote-file",
        default=None,
        help="Remote file path inside HF checkpoint repo (downloaded via scripts/hf_sync.py)",
    )
    parser.add_argument(
        "--hf-repo",
        default="your-hf-account/chromis-checkpoints",
        help="Private Hugging Face checkpoint repo ID",
    )
    parser.add_argument("--cache-dir", default="/tmp/deltakmer_ckpts", help="Local cache dir for HF downloads")
    parser.add_argument("--config", default=None, help="Fallback YAML config if checkpoint omits model_cfg")
    parser.add_argument("--variant", default=None, help="Optional model variant override")
    parser.add_argument(
        "--hf-baseline",
        default=None,
        help=(
            "Evaluate a published external HuggingFace DNA SOTA model instead of a DeltaKmer checkpoint "
            "(aliases: nt-v2-50m, dnabert2, caduceus-ps, hyenadna-small-32k, or any HF repo ID)."
        ),
    )
    parser.add_argument(
        "--no-hf-trust-remote-code",
        dest="hf_trust_remote_code",
        action="store_false",
        default=True,
        help="Disable trust_remote_code=True when loading --hf-baseline models",
    )
    parser.add_argument(
        "--mode",
        choices=["linear_probe", "finetune", "both"],
        default="both",
        help="Evaluation mode for classification suites (linear_probe, finetune, or both).",
    )
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated random seeds")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation fraction carved from train split")
    parser.add_argument("--tasks", default=None, help="Optional comma-separated subset of tasks within suite")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Optional sequence truncation cap")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on train samples per task")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional cap on test samples per task")

    # Linear probe & fine-tuning hyperparameters
    parser.add_argument("--embed-batch-size", type=int, default=64, help="Batch size for frozen embedding extraction")
    parser.add_argument("--probe-epochs", type=int, default=30, help="Linear probe epochs")
    parser.add_argument("--probe-batch-size", type=int, default=128, help="Linear probe batch size")
    parser.add_argument("--probe-lr", type=float, default=1e-3, help="Linear probe learning rate")
    parser.add_argument("--ft-epochs", type=int, default=5, help="Full fine-tuning epochs")
    parser.add_argument("--ft-batch-size", type=int, default=32, help="Full fine-tuning effective batch size")
    parser.add_argument(
        "--ft-max-tokens-per-batch",
        type=int,
        default=32768,
        help="Max tokens per microbatch (auto gradient-accumulates to match --ft-batch-size without OOM)",
    )
    parser.add_argument("--ft-lr", type=float, default=1e-4, help="Full fine-tuning learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping norm")

    # VEP options
    parser.add_argument(
        "--vep-tasks",
        default=",".join(VEP_DEFAULT_TASKS),
        help="Comma-separated InstaDeepAI/genomics-long-range-benchmark VEP task names",
    )
    parser.add_argument(
        "--vep-lengths",
        default=",".join(str(x) for x in VEP_DEFAULT_LENGTHS),
        help="Comma-separated context lengths (bp) for VEP zero-shot LLR",
    )
    parser.add_argument("--vep-batch-size", type=int, default=8, help="Base batch size at 4k bp for VEP")
    parser.add_argument("--vep-max-samples", type=int, default=1000, help="Max variants per VEP task")
    parser.add_argument("--vep-vcf", default=None, help="Optional local ClinVar GRCh38 VCF(.gz) path")
    parser.add_argument("--vep-fasta", default=None, help="Optional local GRCh38 FASTA path for --vep-vcf")

    # Held-out chromosome identical-batch MLM test options (--suite mlm_test)
    parser.add_argument("--mlm-fasta", default="/content/data/grch38/test.fa", help="FASTA file for --suite mlm_test")
    parser.add_argument("--mlm-chroms", default="chr22", help="Comma-separated held-out chroms for --suite mlm_test")
    parser.add_argument("--mlm-seq-len", type=int, default=4096, help="Chunk length (bp) for --suite mlm_test")
    parser.add_argument("--mlm-batches", type=int, default=128, help="Number of fixed batches for --suite mlm_test")
    parser.add_argument("--mlm-batch-size", type=int, default=4, help="Batch size for --suite mlm_test")
    parser.add_argument("--mlm-mask-prob", type=float, default=0.15, help="Mask probability for --suite mlm_test")
    parser.add_argument("--mlm-seed", type=int, default=42, help="Deterministic masking seed for --suite mlm_test")

    # RC-flip consistency & checkpoint statistical comparison options
    parser.add_argument("--no-rc-check", action="store_true", help="Disable empirical RC-flip consistency evaluation")
    parser.add_argument(
        "--rc-check-vep-max",
        type=int,
        default=128,
        help="Max variants per VEP length for empirical RC LLR consistency check",
    )
    parser.add_argument(
        "--compare-json",
        nargs=2,
        metavar=("CAND_JSON", "BASE_JSON"),
        default=None,
        help="Compare two eval JSON logs via paired bootstrap 95%% CI & Wilcoxon signed-rank test (CPU-only)",
    )
    parser.add_argument("--compare-suite", default="nt18", help="Suite key for --compare-json")
    parser.add_argument("--compare-mode", default="finetune", help="Mode key for --compare-json (finetune|linear_probe)")
    parser.add_argument("--compare-metric", default="mcc", help="Metric key for --compare-json (mcc|accuracy|macro_f1|auroc)")
    parser.add_argument("--compare-boot", type=int, default=10000, help="Bootstrap resamples for --compare-json")
    parser.add_argument("--compare-out", default=None, help="Optional output JSON path for --compare-json")

    # Runtime options
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="AMP precision on CUDA")
    parser.add_argument("--no-fla", action="store_true", help="Disable flash-linear-attention Triton kernel")
    parser.add_argument(
        "--no-grad-checkpoint",
        action="store_true",
        help="Disable gradient_checkpointing on loaded DeltaKmer models (faster FT on short sequences)",
    )
    parser.add_argument("--out-json", default=None, help="Output JSON path (default: experiments/logs/eval_<name>.json)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume completed classification tasks and per-seed FT progress from existing --out-json",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run pure-Python verification checks and exit")
    return parser


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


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

    if args.dry_run:
        run_dry_run_checks()
        return

    if args.compare_json:
        cand = json.loads(Path(args.compare_json[0]).read_text(encoding="utf-8"))
        base = json.loads(Path(args.compare_json[1]).read_text(encoding="utf-8"))
        cmp_res = compare_eval_reports(
            cand,
            base,
            suite=args.compare_suite,
            mode=args.compare_mode,
            metric=args.compare_metric,
            n_boot=args.compare_boot,
            seed=42,
        )
        text = json.dumps(_sanitize_for_json(cmp_res), indent=2, allow_nan=False)
        if args.compare_out:
            out_p = Path(args.compare_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text, encoding="utf-8")
            print(f"[eval:compare] Saved statistical comparison to {out_p}")
        else:
            print(text)
        return

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        if args.dtype == "bf16" and _native_bf16_supported():
            use_amp, amp_dtype = True, torch.bfloat16
        elif args.dtype in ("bf16", "fp16"):
            use_amp, amp_dtype = True, torch.float16
        else:
            use_amp, amp_dtype = False, torch.float32
    else:
        use_amp, amp_dtype = False, torch.float32

    suites_to_run = ["nt18", "gb8", "vep"] if args.suite == "all" else [args.suite]
    task_override = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    out_path = Path(args.out_json) if args.out_json else (REPO_ROOT / "experiments" / "logs" / f"eval_{args.name}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resumed_suites = _load_resumed_suite_tasks(out_path, args.resume)

    # External published SOTA HuggingFace DNA baseline mode (--hf-baseline)
    if args.hf_baseline:
        hf_model_id = resolve_hf_baseline_id(args.hf_baseline)
        report = {
            "name": args.name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hf_baseline": hf_model_id,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "dtype": str(amp_dtype).replace("torch.", ""),
            "mode": args.mode,
            "seeds": [int(s.strip()) for s in args.seeds.split(",") if s.strip()],
            "suites": {},
        }

        def _save_partial_hf(suite_key: str, partial_tasks: dict[str, Any]) -> None:
            report["suites"][suite_key] = {"tasks": partial_tasks, "partial": True}
            _write_json_atomic(out_path, report)

        for suite in suites_to_run:
            if suite == "nt3":
                tasks = task_override or NT3_TASKS
                report["suites"]["nt3"] = evaluate_hf_classification_suite(
                    "nt3", tasks, load_nt_task_splits, hf_model_id, args, device, use_amp, amp_dtype,
                    on_task_complete=_save_partial_hf, initial_task_reports=resumed_suites.get("nt3"),
                )
            elif suite == "nt18":
                tasks = task_override or NT18_TASKS
                report["suites"]["nt18"] = evaluate_hf_classification_suite(
                    "nt18", tasks, load_nt_task_splits, hf_model_id, args, device, use_amp, amp_dtype,
                    on_task_complete=_save_partial_hf, initial_task_reports=resumed_suites.get("nt18"),
                )
            elif suite == "gb8":
                tasks = task_override or GB8_TASKS
                report["suites"]["gb8"] = evaluate_hf_classification_suite(
                    "gb8", tasks, load_gb_task_splits, hf_model_id, args, device, use_amp, amp_dtype,
                    on_task_complete=_save_partial_hf, initial_task_reports=resumed_suites.get("gb8"),
                )
            elif suite == "vep":
                report["suites"]["vep"] = evaluate_hf_vep_suite(
                    hf_model_id, args, device, use_amp, amp_dtype
                )

        out_path.write_text(json.dumps(_sanitize_for_json(report), indent=2, allow_nan=False), encoding="utf-8")
        print(f"[eval:hf] Saved external baseline evaluation report to {out_path}", flush=True)
        return

    ckpt_path = resolve_checkpoint_path(args.ckpt, args.hf_remote_file, args.hf_repo, args.cache_dir)
    ckpt_obj: dict[str, Any] = {}
    full_sd: dict[str, Any] | None = None
    backbone_sd: dict[str, Any] | None = None
    ckpt_step: int | None = None

    if ckpt_path is not None:
        print(f"[eval] Loading checkpoint: {ckpt_path}")
        try:
            ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt_obj = torch.load(ckpt_path, map_location="cpu")
        full_sd = ckpt_obj.get("model", ckpt_obj)
        backbone_sd = extract_backbone_state_dict(full_sd)
        ckpt_step = ckpt_obj.get("step")

    model_cfg = load_deltakmer_config_from_ckpt(
        ckpt_obj,
        fallback_yaml=args.config,
        variant_override=args.variant,
        min_max_seq_len=args.max_seq_len,
    )
    if args.no_grad_checkpoint:
        _disable_grad_checkpointing(model_cfg)
        print("[eval] Disabled gradient_checkpointing (--no-grad-checkpoint).", flush=True)

    report: dict[str, Any] = {
        "name": args.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "hf_remote_file": args.hf_remote_file,
        "checkpoint_step": ckpt_step,
        "model_cfg": dataclasses.asdict(model_cfg),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": str(amp_dtype).replace("torch.", ""),
        "mode": args.mode,
        "seeds": [int(s.strip()) for s in args.seeds.split(",") if s.strip()],
        "suites": {},
    }

    def _save_partial(suite_key: str, partial_tasks: dict[str, Any]) -> None:
        report["suites"][suite_key] = {"tasks": partial_tasks, "partial": True}
        _write_json_atomic(out_path, report)

    for suite in suites_to_run:
        if suite == "nt3":
            tasks = task_override or NT3_TASKS
            report["suites"]["nt3"] = evaluate_classification_suite(
                "nt3", tasks, load_nt_task_splits, model_cfg, backbone_sd, args, device, use_amp, amp_dtype,
                on_task_complete=_save_partial, initial_task_reports=resumed_suites.get("nt3"),
            )
        elif suite == "nt18":
            tasks = task_override or NT18_TASKS
            report["suites"]["nt18"] = evaluate_classification_suite(
                "nt18", tasks, load_nt_task_splits, model_cfg, backbone_sd, args, device, use_amp, amp_dtype,
                on_task_complete=_save_partial, initial_task_reports=resumed_suites.get("nt18"),
            )
        elif suite == "gb8":
            tasks = task_override or GB8_TASKS
            report["suites"]["gb8"] = evaluate_classification_suite(
                "gb8", tasks, load_gb_task_splits, model_cfg, backbone_sd, args, device, use_amp, amp_dtype,
                on_task_complete=_save_partial, initial_task_reports=resumed_suites.get("gb8"),
            )
        elif suite == "vep":
            report["suites"]["vep"] = evaluate_vep_suite(
                model_cfg, full_sd, args, device, use_amp, amp_dtype
            )
        elif suite == "mlm_test":
            report["suites"]["mlm_test"] = evaluate_mlm_test_suite(
                model_cfg, full_sd, args, device, use_amp, amp_dtype
            )

    _write_json_atomic(out_path, report)
    print(f"[eval] Saved evaluation report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
