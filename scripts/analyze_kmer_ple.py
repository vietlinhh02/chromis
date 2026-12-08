#!/usr/bin/env python3
"""Biological interpretability & statistical enrichment analyzer for DeltaKmer RC-PLE tables.

Extracts per-layer gate weights and L2 norms (both raw embedding norm and effective
projected-gated residual norm) for 3-mer and 6-mer RC-PLE tables across early, middle,
and late layers. Collapses reverse-complement pairs into canonical double-stranded k-mers
(32 canonical 3-mers; 2,080 canonical 6-mers), matches against curated biological motif
families (TATA-box, CAAT-box, GC-box, splice donor/acceptor, Kozak, poly-A, CTCF core,
CpG islands, start/stop codons), and computes:
  - Exact one-sided Hypergeometric / Fisher enrichment p-values & fold enrichment
  - Exact threshold-free Mann-Whitney U rank-sum AUROC & p-values
  - Seeded Monte-Carlo permutation p-values on mean norm elevation
  - Benjamini-Hochberg FDR q-values across motif families
  - Layer-depth Spearman correlation (shallow vs. deep motif specialization)

Saves structured JSON to `experiments/logs/motif_ple.json`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from deltakmer.tokenizer import kmer_id_to_str, rc_kmer_id, reverse_complement_str  # noqa: E402

# ---------------------------------------------------------------------------
# Curated Biological Motif Families (canonicalized automatically below)
# ---------------------------------------------------------------------------

RAW_BIOLOGICAL_6MER_FAMILIES: dict[str, list[str]] = {
    "tata_box": [
        "TATAAA", "TATATA", "CTATAA", "ATAAAA", "TATAAG", "TTATAA",
    ],
    "caat_box": [
        "CCAATC", "CCAATT", "GGCCAA", "GCCAAT", "ACCAAT", "TCCAAT",
    ],
    "gc_box": [
        "GGGCGG", "GGGCGT", "GGGCGA", "CGGGCG", "TGGGCG", "AGGCGG",
    ],
    "splice_donor": [
        "GTAAGT", "GTGAGT", "GTAGGT", "GTAAGG", "CAGGTA", "AGGTAA", "AGGTAG", "GTACGT",
    ],
    "splice_acceptor": [
        "TTTTAG", "TTTCAG", "TTCCAG", "CTCTAG", "TCTCAG", "CCACAG", "TCCTAG", "CCTCAG", "TTCTAG",
    ],
    "kozak": [
        "GCCACC", "ACCATG", "GCCATG", "CCATGG", "AACATG", "ACGATG", "CCACCA",
    ],
    "polya_signal": [
        "AATAAA", "ATTAAA", "AGTAAA", "CATAAA", "GATAAA", "AATATA",
    ],
    "ctcf_core": [
        "CCAGCG", "CCAGGG", "CACCAG", "CAGGGG", "GGGGCG", "GGGCGC", "GCAGCG", "CGCCAG",
    ],
    "cpg_island": [
        "CGCGCG", "GCGCGC", "CGGCCG", "CGCCGC", "GCGCCG", "CGCGCC", "CCGGCG", "GGCCGC", "CGACGA", "CGTACG",
    ],
}

RAW_BIOLOGICAL_3MER_FAMILIES: dict[str, list[str]] = {
    "start_codon": ["ATG"],
    "stop_codon": ["TAA", "TAG", "TGA"],
    "cpg_3mer": ["CGA", "CGC", "CGG", "CGT", "ACG", "CCG", "GCG", "TCG"],
    "tata_at_3mer": ["TAT", "ATA", "AAA", "TTT"],
    "splice_3mer": ["GTA", "GTG", "CAG", "AGG"],
}


def canonical_kmer(seq: str) -> str:
    """Return lexicographically smaller representative of {seq, RC(seq)}."""
    rc = reverse_complement_str(seq)
    return seq if seq <= rc else rc


def build_canonical_kmer_groups(k: int) -> list[tuple[str, str, list[int]]]:
    """Return sorted list of `(canon_str, rc_str, [1-based kmer_ids])` covering all 4^k k-mers.

    For k=3: 32 canonical groups (each size 2).
    For k=6: 2,080 canonical groups (64 palindromes of size 1 + 2,016 pairs of size 2).
    """
    seen: set[int] = set()
    groups: list[tuple[str, str, list[int]]] = []
    for kid in range(1, (4 ** k) + 1):
        if kid in seen:
            continue
        rkid = rc_kmer_id(kid, k)
        seen.add(kid)
        seen.add(rkid)
        s1 = kmer_id_to_str(kid, k)
        s2 = kmer_id_to_str(rkid, k)
        if kid == rkid:
            groups.append((s1, s1, [kid]))
        elif s1 <= s2:
            groups.append((s1, s2, [kid, rkid]))
        else:
            groups.append((s2, s1, [rkid, kid]))
    groups.sort(key=lambda g: g[0])
    return groups


def build_canonical_motif_sets(raw_families: dict[str, list[str]]) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    """Canonicalize motif families and build reverse lookup `canon_kmer -> [family_names]`."""
    fam_sets: dict[str, set[str]] = {}
    kmer_to_fams: dict[str, list[str]] = {}
    for fam, motifs in raw_families.items():
        cset = {canonical_kmer(m.upper()) for m in motifs}
        fam_sets[fam] = cset
        for c in sorted(cset):
            kmer_to_fams.setdefault(c, []).append(fam)
    return fam_sets, kmer_to_fams


# ---------------------------------------------------------------------------
# Exact Pure-Python Statistical Enrichment Tests (No SciPy Required)
# ---------------------------------------------------------------------------

def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hypergeom_sf_exact(x: int, total_n: int, motif_m: int, draw_k: int) -> float:
    """Exact one-sided upper-tail hypergeometric p-value P(X >= x).

    Equivalent to `scipy.stats.hypergeom.sf(x - 1, total_n, motif_m, draw_k)` and
    one-sided Fisher's exact test (`alternative='greater'`).
    """
    if x <= 0:
        return 1.0
    max_x = min(motif_m, draw_k)
    if x > max_x:
        return 0.0
    log_denom = _log_comb(total_n, draw_k)
    log_probs = [
        _log_comb(motif_m, i) + _log_comb(total_n - motif_m, draw_k - i) - log_denom
        for i in range(x, max_x + 1)
    ]
    max_lp = max(log_probs)
    p_val = math.exp(max_lp) * sum(math.exp(lp - max_lp) for lp in log_probs)
    return min(1.0, max(0.0, p_val))


def mann_whitney_u_greater(
    target_scores: Sequence[float],
    background_scores: Sequence[float],
) -> dict[str, float]:
    """Exact Mann-Whitney U / rank-sum test (H1: target > background) with tie correction."""
    n1 = len(target_scores)
    n0 = len(background_scores)
    if n1 == 0 or n0 == 0:
        return {"u_stat": 0.0, "auroc": 0.5, "z_score": 0.0, "p_value": 1.0}

    combined = [(float(v), 1) for v in target_scores] + [(float(v), 0) for v in background_scores]
    combined.sort(key=lambda x: x[0])
    n = n1 + n0

    ranks_sum_1 = 0.0
    tie_term = 0.0
    i = 0
    while i < n:
        j = i + 1
        val = combined[i][0]
        while j < n and combined[j][0] == val:
            j += 1
        t = j - i
        if t > 1:
            tie_term += t * (t * t - 1)
        avg_rank = 0.5 * (i + 1 + j)
        for m in range(i, j):
            if combined[m][1] == 1:
                ranks_sum_1 += avg_rank
        i = j

    u1 = ranks_sum_1 - n1 * (n1 + 1) / 2.0
    auroc = u1 / (n1 * n0)
    mu = n1 * n0 / 2.0
    sigma_sq = (n1 * n0 / 12.0) * ((n + 1.0) - (tie_term / (n * (n - 1.0)) if n > 1 else 0.0))
    if sigma_sq <= 0.0:
        return {"u_stat": u1, "auroc": auroc, "z_score": 0.0, "p_value": 1.0}
    z = (u1 - mu) / math.sqrt(sigma_sq)
    # One-sided upper tail: P(Z >= z) = 0.5 * erfc(z / sqrt(2))
    p_val = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {
        "u_stat": round(u1, 4),
        "auroc": round(auroc, 6),
        "z_score": round(z, 5),
        "p_value": p_val,
    }


def permutation_mean_test_greater(
    all_scores: Sequence[float],
    target_indices: Sequence[int],
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Seeded Monte-Carlo permutation test for H1: mean(target) > mean(background)."""
    n = len(all_scores)
    m = len(target_indices)
    if m == 0 or m >= n or n_perm <= 0:
        return {"obs_mean_diff": 0.0, "p_value": 1.0, "n_perm": 0}

    total_sum = sum(all_scores)
    obs_target_sum = sum(all_scores[i] for i in target_indices)
    obs_target_mean = obs_target_sum / m
    obs_bg_mean = (total_sum - obs_target_sum) / (n - m)
    obs_diff = obs_target_mean - obs_bg_mean

    rng = random.Random(seed)
    ge_count = 0
    for _ in range(n_perm):
        sample_sum = sum(all_scores[i] for i in rng.sample(range(n), m))
        if sample_sum >= obs_target_sum - 1e-12:
            ge_count += 1

    # Phipson & Smyth (2010) exact Monte-Carlo p-value estimate
    p_val = (ge_count + 1) / (n_perm + 1)
    return {
        "obs_target_mean": round(obs_target_mean, 6),
        "obs_bg_mean": round(obs_bg_mean, 6),
        "obs_mean_diff": round(obs_diff, 6),
        "p_value": p_val,
        "n_perm": n_perm,
    }


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        rank = rank_rev + 1
        p = indexed[rank_rev][1]
        q = min(running_min, p * m / rank)
        q_sorted[rank_rev] = min(1.0, max(0.0, q))
        running_min = q_sorted[rank_rev]
    out = [0.0] * m
    for (orig_idx, _), q in zip(indexed, q_sorted):
        out[orig_idx] = q
    return out


def spearman_rank_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation between two equal-length numeric series."""
    n = len(x)
    if n < 2 or n != len(y):
        return 0.0

    def _ranks(vals: Sequence[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i + 1
            while j < n and vals[order[j]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + 1 + j)
            for k in range(i, j):
                r[order[k]] = avg
            i = j
        return r

    rx = _ranks(x)
    ry = _ranks(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return num / (dx * dy)


def zscore_values(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    if n == 0:
        return []
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / max(1, n)
    std = math.sqrt(var)
    if std <= 1e-12:
        return [0.0] * n
    return [(v - mean) / std for v in vals]


def normalized_entropy(vals: Sequence[float]) -> float:
    """Entropy of L1-normalized positive norms divided by log(N) in [0, 1]."""
    n = len(vals)
    total = sum(max(0.0, v) for v in vals)
    if n <= 1 or total <= 0.0:
        return 0.0
    h = 0.0
    for v in vals:
        p = max(0.0, v) / total
        if p > 0.0:
            h -= p * math.log(p)
    return h / math.log(n)


def partition_layer_stages(n_layers: int) -> dict[str, list[int]]:
    """Partition [0, n_layers) into early / middle / late layer index lists."""
    if n_layers <= 0:
        return {"early": [], "middle": [], "late": []}
    if n_layers == 1:
        return {"early": [0], "middle": [], "late": []}
    if n_layers == 2:
        return {"early": [0], "middle": [], "late": [1]}
    b1 = n_layers // 3
    b2 = (2 * n_layers) // 3
    return {
        "early": list(range(0, b1)),
        "middle": list(range(b1, b2)),
        "late": list(range(b2, n_layers)),
    }


def evaluate_canonical_enrichment(
    canon_kmers: Sequence[str],
    canon_scores: Sequence[float],
    fam_sets: dict[str, set[str]],
    enrichment_top_k: int,
    n_perm: int,
    seed: int,
) -> dict[str, Any]:
    """Compute Hypergeometric, Mann-Whitney U, Permutation, and BH-FDR enrichment."""
    n_total = len(canon_kmers)
    eff_top_k = min(enrichment_top_k, n_total)
    order = sorted(range(n_total), key=lambda i: canon_scores[i], reverse=True)
    top_set = {canon_kmers[i] for i in order[:eff_top_k]}
    kmer_to_idx = {km: i for i, km in enumerate(canon_kmers)}
    z_scores = zscore_values(canon_scores)

    all_bio_set: set[str] = set()
    for s in fam_sets.values():
        all_bio_set |= s

    families_to_test: dict[str, set[str]] = {"all_biological_motifs": all_bio_set}
    families_to_test.update(fam_sets)

    raw_results: dict[str, dict[str, Any]] = {}
    fam_names: list[str] = []
    hyper_pvals: list[float] = []
    mw_pvals: list[float] = []
    perm_pvals: list[float] = []

    for f_idx, (fname, mset) in enumerate(families_to_test.items()):
        present = sorted(mset & set(kmer_to_idx.keys()))
        m_size = len(present)
        if m_size == 0:
            continue
        target_idxs = [kmer_to_idx[c] for c in present]
        bg_idxs = [i for i in range(n_total) if canon_kmers[i] not in mset]

        overlap_kmers = sorted(top_set & mset)
        x = len(overlap_kmers)
        expected = eff_top_k * (m_size / n_total)
        fold_enrichment = (x / expected) if expected > 0 else 0.0

        # 2x2 contingency table for odds ratio (Haldane-Anscombe 0.5 smoothing if any 0 cell)
        a = x
        b = eff_top_k - x
        c = m_size - x
        d = n_total - m_size - eff_top_k + x
        if min(a, b, c, d) == 0:
            odds_ratio = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
        else:
            odds_ratio = (a * d) / (b * c)

        p_hyper = hypergeom_sf_exact(x, n_total, m_size, eff_top_k)
        mw = mann_whitney_u_greater(
            [canon_scores[i] for i in target_idxs],
            [canon_scores[i] for i in bg_idxs],
        )
        perm = permutation_mean_test_greater(
            canon_scores,
            target_idxs,
            n_perm=n_perm,
            seed=seed + f_idx * 97,
        )
        mean_z = sum(z_scores[i] for i in target_idxs) / m_size

        raw_results[fname] = {
            "universe_size": n_total,
            "motif_count": m_size,
            "top_k": eff_top_k,
            "overlap_count": x,
            "overlap_kmers": overlap_kmers,
            "expected_overlap": round(expected, 4),
            "fold_enrichment": round(fold_enrichment, 4),
            "odds_ratio": round(odds_ratio, 4),
            "mean_zscore": round(mean_z, 5),
            "hypergeom_p": p_hyper,
            "mann_whitney_auroc": mw["auroc"],
            "mann_whitney_z": mw["z_score"],
            "mann_whitney_p": mw["p_value"],
            "perm_mean_diff": perm["obs_mean_diff"],
            "perm_p": perm["p_value"],
            "perm_n": perm["n_perm"],
        }
        if fname != "all_biological_motifs":
            fam_names.append(fname)
            hyper_pvals.append(p_hyper)
            mw_pvals.append(mw["p_value"])
            perm_pvals.append(perm["p_value"])

    # Apply Benjamini-Hochberg FDR across individual biological motif families
    q_hyper = benjamini_hochberg_fdr(hyper_pvals)
    q_mw = benjamini_hochberg_fdr(mw_pvals)
    q_perm = benjamini_hochberg_fdr(perm_pvals)
    for fname, qh, qm, qp in zip(fam_names, q_hyper, q_mw, q_perm):
        raw_results[fname]["hypergeom_fdr_q"] = qh
        raw_results[fname]["mann_whitney_fdr_q"] = qm
        raw_results[fname]["perm_fdr_q"] = qp

    return raw_results


# ---------------------------------------------------------------------------
# Core Analysis Driver (Works on Torch Checkpoints OR Pure-Python Dicts)
# ---------------------------------------------------------------------------

def analyze_layer_tables_pure(
    layer_records: list[dict[str, Any]],
    top_k_display: int = 20,
    enrichment_top_k_6: int = 100,
    enrichment_top_k_3: int = 8,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Analyze extracted per-layer RC-PLE norms & gate stats in pure Python.

    Each element of `layer_records` has:
      - `layer`: int
      - `gate_stats`: dict (mean_abs, l2, max_abs, std)
      - `raw_norms`: dict[int, list[float]] (length 4^k + 1, index 0 = UNK)
      - `eff_norms`: dict[int, list[float]] (projected * gate L2 norms, length 4^k + 1)
    """
    n_layers = len(layer_records)
    stages = partition_layer_stages(n_layers)

    groups_by_k = {
        3: build_canonical_kmer_groups(3),
        6: build_canonical_kmer_groups(6),
    }
    fam_sets_by_k = {
        3: build_canonical_motif_sets(RAW_BIOLOGICAL_3MER_FAMILIES),
        6: build_canonical_motif_sets(RAW_BIOLOGICAL_6MER_FAMILIES),
    }

    layers_out: list[dict[str, Any]] = []
    # Keep per-layer canonical z-scores for stage aggregation & depth trend correlation
    layer_canon_z: dict[int, list[list[float]]] = {3: [], 6: []}
    layer_canon_raw: dict[int, list[list[float]]] = {3: [], 6: []}
    layer_indices_with_k: dict[int, list[int]] = {3: [], 6: []}

    for rec in layer_records:
        l_idx = int(rec["layer"])
        stage_name = next((s for s, idxs in stages.items() if l_idx in idxs), "all")
        l_entry: dict[str, Any] = {
            "layer": l_idx,
            "stage": stage_name,
            "gate": rec["gate_stats"],
            "kmers": {},
        }

        for k in (3, 6):
            if k not in rec["raw_norms"]:
                continue
            raw_n = rec["raw_norms"][k]
            eff_n = rec["eff_norms"].get(k, raw_n)
            groups = groups_by_k[k]
            fam_sets, kmer_to_fams = fam_sets_by_k[k]

            canon_names: list[str] = []
            canon_rc_names: list[str] = []
            canon_raw_scores: list[float] = []
            canon_eff_scores: list[float] = []
            for cname, rcname, kids in groups:
                canon_names.append(cname)
                canon_rc_names.append(rcname)
                canon_raw_scores.append(sum(raw_n[i] for i in kids) / len(kids))
                canon_eff_scores.append(sum(eff_n[i] for i in kids) / len(kids))

            layer_canon_raw[k].append(canon_raw_scores)
            layer_canon_z[k].append(zscore_values(canon_raw_scores))
            layer_indices_with_k[k].append(l_idx)

            # Summary distribution stats
            mean_raw = sum(canon_raw_scores) / len(canon_raw_scores)
            std_raw = math.sqrt(sum((v - mean_raw) ** 2 for v in canon_raw_scores) / len(canon_raw_scores))
            mean_eff = sum(canon_eff_scores) / len(canon_eff_scores)

            # Top-K canonical k-mers sorted by raw L2 norm
            order = sorted(range(len(canon_names)), key=lambda i: canon_raw_scores[i], reverse=True)
            k_disp = min(top_k_display, len(order))
            top_list = []
            for rank, idx in enumerate(order[:k_disp], start=1):
                cn = canon_names[idx]
                top_list.append(
                    {
                        "rank": rank,
                        "canonical_kmer": cn,
                        "rc_kmer": canon_rc_names[idx],
                        "raw_l2_norm": round(canon_raw_scores[idx], 6),
                        "effective_l2_norm": round(canon_eff_scores[idx], 6),
                        "motif_families": kmer_to_fams.get(cn, []),
                    }
                )

            enr_k = enrichment_top_k_6 if k == 6 else enrichment_top_k_3
            enrichment = evaluate_canonical_enrichment(
                canon_names,
                canon_raw_scores,
                fam_sets,
                enrichment_top_k=enr_k,
                n_perm=n_perm,
                seed=seed + l_idx * 1000 + k,
            )

            l_entry["kmers"][f"{k}mer"] = {
                "n_canonical": len(canon_names),
                "raw_norm_mean": round(mean_raw, 6),
                "raw_norm_std": round(std_raw, 6),
                "raw_norm_max": round(max(canon_raw_scores), 6),
                "effective_norm_mean": round(mean_eff, 6),
                "norm_entropy": round(normalized_entropy(canon_raw_scores), 6),
                "top_canonical_kmers": top_list,
                "motif_enrichment": enrichment,
            }
        layers_out.append(l_entry)

    # Stage-level (early / middle / late) aggregation & depth-trend correlations
    stage_summary: dict[str, Any] = {}
    depth_trends: dict[str, Any] = {}

    for stage_name, idxs in stages.items():
        if not idxs:
            continue
        stage_gates = [layer_records[i]["gate_stats"]["mean_abs"] for i in idxs]
        s_entry: dict[str, Any] = {
            "layer_indices": idxs,
            "gate_mean_abs_avg": round(sum(stage_gates) / len(stage_gates), 6),
            "kmers": {},
        }
        for k in (3, 6):
            l_list = layer_indices_with_k[k]
            pos = [p for p, li in enumerate(l_list) if li in idxs]
            if not pos:
                continue
            groups = groups_by_k[k]
            fam_sets, kmer_to_fams = fam_sets_by_k[k]
            canon_names = [g[0] for g in groups]
            # Average z-scored norms across layers in this stage
            n_c = len(canon_names)
            avg_z = [sum(layer_canon_z[k][p][c] for p in pos) / len(pos) for c in range(n_c)]
            avg_raw = [sum(layer_canon_raw[k][p][c] for p in pos) / len(pos) for c in range(n_c)]

            order = sorted(range(n_c), key=lambda i: avg_z[i], reverse=True)
            k_disp = min(top_k_display, n_c)
            top_stage = [
                {
                    "rank": r,
                    "canonical_kmer": canon_names[idx],
                    "rc_kmer": groups[idx][1],
                    "mean_zscore": round(avg_z[idx], 5),
                    "mean_raw_l2_norm": round(avg_raw[idx], 6),
                    "motif_families": kmer_to_fams.get(canon_names[idx], []),
                }
                for r, idx in enumerate(order[:k_disp], start=1)
            ]

            enr_k = enrichment_top_k_6 if k == 6 else enrichment_top_k_3
            stage_offset = {"early": 100, "middle": 200, "late": 300}.get(stage_name, 400)
            enr = evaluate_canonical_enrichment(
                canon_names,
                avg_z,
                fam_sets,
                enrichment_top_k=enr_k,
                n_perm=n_perm,
                seed=seed + stage_offset + k,
            )
            s_entry["kmers"][f"{k}mer"] = {
                "top_canonical_kmers": top_stage,
                "motif_enrichment": enr,
            }
        stage_summary[stage_name] = s_entry

    # Compute layer-depth Spearman correlation per motif family
    for k in (3, 6):
        l_list = layer_indices_with_k[k]
        if len(l_list) < 2:
            continue
        groups = groups_by_k[k]
        fam_sets, _ = fam_sets_by_k[k]
        kmer_to_idx = {g[0]: i for i, g in enumerate(groups)}
        fam_trends: dict[str, Any] = {}
        for fname, mset in fam_sets.items():
            idxs = [kmer_to_idx[c] for c in sorted(mset) if c in kmer_to_idx]
            if not idxs:
                continue
            per_layer_z = [
                sum(layer_canon_z[k][p][i] for i in idxs) / len(idxs)
                for p in range(len(l_list))
            ]
            rho = spearman_rank_corr([float(x) for x in l_list], per_layer_z)
            fam_trends[fname] = {
                "spearman_rho_vs_depth": round(rho, 5),
                "per_layer_mean_zscore": [round(v, 5) for v in per_layer_z],
            }
        depth_trends[f"{k}mer"] = fam_trends

    return {
        "n_layers": n_layers,
        "stages": stages,
        "layers": layers_out,
        "stage_summary": stage_summary,
        "depth_trends": depth_trends,
    }


def extract_layer_records_from_torch_ckpt(ckpt_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load PyTorch checkpoint and extract per-layer gate & raw/effective k-mer L2 norms."""
    import torch

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    meta = {
        "checkpoint": str(ckpt_path),
        "step": ckpt.get("step") if isinstance(ckpt, dict) else None,
        "model_cfg": ckpt.get("model_cfg") if isinstance(ckpt, dict) else None,
    }

    # Handle both `backbone.layers.i.rc_ple.*` and `layers.i.rc_ple.*` key prefixes
    prefix = "backbone.layers." if any(k.startswith("backbone.layers.") for k in sd.keys()) else "layers."
    layer_records: list[dict[str, Any]] = []
    layer_idx = 0
    while f"{prefix}{layer_idx}.rc_ple.gate" in sd:
        gate = sd[f"{prefix}{layer_idx}.rc_ple.gate"].float()  # [d_model]
        proj_key = f"{prefix}{layer_idx}.rc_ple.proj.weight"
        proj_w = sd[proj_key].float() if proj_key in sd else None  # [d_model, ple_dim]

        gate_stats = {
            "mean_abs": round(gate.abs().mean().item(), 6),
            "l2": round(gate.norm().item(), 6),
            "max_abs": round(gate.abs().max().item(), 6),
            "std": round(gate.std(unbiased=False).item(), 6),
        }

        raw_norms: dict[int, list[float]] = {}
        eff_norms: dict[int, list[float]] = {}
        for k in (3, 6):
            w_key = f"{prefix}{layer_idx}.rc_ple.tables.{k}.weight"
            if w_key not in sd:
                continue
            w = sd[w_key].float()  # [4^k + 1, ple_dim]
            rn = w.norm(dim=-1)
            rn[0] = 0.0
            raw_norms[k] = rn.tolist()

            if proj_w is not None:
                # Effective residual delta per k-mer: (w @ proj_w.T) * gate -> [4^k + 1, d_model]
                eff = (w @ proj_w.t()) * gate.unsqueeze(0)
                en = eff.norm(dim=-1)
                en[0] = 0.0
                eff_norms[k] = en.tolist()
            else:
                eff_norms[k] = raw_norms[k]

        layer_records.append(
            {
                "layer": layer_idx,
                "gate_stats": gate_stats,
                "raw_norms": raw_norms,
                "eff_norms": eff_norms,
            }
        )
        layer_idx += 1

    if not layer_records:
        raise ValueError(
            f"No RC-PLE parameters (`{prefix}0.rc_ple.gate`) found in checkpoint {ckpt_path}. "
            "Ensure this is a DeltaKmer (`use_rc_ple=True`) checkpoint."
        )
    return meta, layer_records


def resolve_checkpoint_path(
    ckpt: str | None,
    hf_remote_file: str | None,
    hf_repo: str,
    cache_dir: str,
) -> Path:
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
            return local_target
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "hf_sync.py"),
            "--repo",
            hf_repo,
            "download",
            "--remote-file",
            hf_remote_file,
            "--local-dir",
            str(dst_dir),
        ]
        subprocess.run(cmd, check=True)
        if not local_target.exists():
            matches = list(dst_dir.rglob(Path(hf_remote_file).name))
            if matches:
                return matches[0]
            raise FileNotFoundError(f"Downloaded checkpoint not found under {dst_dir}")
        return local_target
    raise ValueError("Provide either `--ckpt` or `--hf-remote-file` (or run with `--dry-run`).")


# ---------------------------------------------------------------------------
# Causal RC-PLE Layer-Knockout Analysis (--knockout-eval)
# ---------------------------------------------------------------------------

def find_motif_site_mask(
    raw_token_ids: Sequence[int],
    canon_motif_set: set[str],
    k: int = 6,
) -> list[bool]:
    """Return per-position boolean mask marking bases inside any canonical biological k-mer.

    Computed strictly on the unmasked validation sequence (for post-hoc stratified loss
    attribution only — NEVER fed to the model).
    """
    from deltakmer.tokenizer import BASE4_TO_CHAR, TOKEN_TO_BASE4

    n = len(raw_token_ids)
    mask = [False] * n
    if n < k or not canon_motif_set:
        return mask

    chars = [BASE4_TO_CHAR[TOKEN_TO_BASE4[t]] if t in TOKEN_TO_BASE4 else "N" for t in raw_token_ids]
    seq = "".join(chars)
    for i in range(n - k + 1):
        sub = seq[i : i + k]
        if "N" in sub:
            continue
        if canonical_kmer(sub) in canon_motif_set:
            for p in range(i, i + k):
                mask[p] = True
    return mask


def compute_knockout_delta(
    intact_loss: float,
    ko_loss: float,
    intact_motif_loss: float | None = None,
    ko_motif_loss: float | None = None,
    intact_bg_loss: float | None = None,
    ko_bg_loss: float | None = None,
) -> dict[str, Any]:
    """Compute MLM loss & perplexity deltas for a causal RC-PLE knockout intervention."""
    intact_ppl = math.exp(min(intact_loss, 20.0))
    ko_ppl = math.exp(min(ko_loss, 20.0))
    delta_loss = ko_loss - intact_loss
    delta_ppl = ko_ppl - intact_ppl
    rel_ppl_pct = (100.0 * delta_ppl / intact_ppl) if intact_ppl > 0.0 else 0.0

    rec: dict[str, Any] = {
        "loss": round(ko_loss, 6),
        "ppl": round(ko_ppl, 5),
        "delta_loss": round(delta_loss, 6),
        "delta_ppl": round(delta_ppl, 5),
        "rel_ppl_increase_pct": round(rel_ppl_pct, 4),
    }
    if intact_motif_loss is not None and ko_motif_loss is not None:
        m_delta = ko_motif_loss - intact_motif_loss
        rec["motif_site_loss"] = round(ko_motif_loss, 6)
        rec["motif_site_delta_loss"] = round(m_delta, 6)
    if intact_bg_loss is not None and ko_bg_loss is not None:
        b_delta = ko_bg_loss - intact_bg_loss
        rec["bg_site_loss"] = round(ko_bg_loss, 6)
        rec["bg_site_delta_loss"] = round(b_delta, 6)
    if (
        intact_motif_loss is not None
        and ko_motif_loss is not None
        and intact_bg_loss is not None
        and ko_bg_loss is not None
    ):
        rec["motif_vs_bg_excess_delta"] = round(
            (ko_motif_loss - intact_motif_loss) - (ko_bg_loss - intact_bg_loss), 6
        )
    return rec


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


def run_rc_ple_knockout_eval(
    ckpt_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Measure causal validation MLM loss/PPL increase when knocking out RC-PLE gates/tables."""
    import torch
    import torch.nn.functional as F

    from deltakmer.config import DeltaKmerConfig, load_yaml_config
    from deltakmer.data import apply_mlm_mask_ids, generate_synthetic_dna_batch, iter_fasta_sequences
    from deltakmer.model import DeltaKmerForMaskedLM
    from deltakmer.tokenizer import DNATokenizer

    t0 = time.time()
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

    try:
        ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt_obj = torch.load(ckpt_path, map_location="cpu")

    valid_fields = {f.name for f in dataclasses.fields(DeltaKmerConfig)}
    if isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("model_cfg"), dict):
        filtered = {k: v for k, v in ckpt_obj["model_cfg"].items() if k in valid_fields}
        model_cfg = DeltaKmerConfig(**filtered)
    elif args.config:
        _, _, model_cfg, _ = load_yaml_config(args.config)
    else:
        raise ValueError("Knockout eval requires `model_cfg` inside checkpoint or `--config` fallback.")

    if model_cfg.max_seq_len < args.knockout_seq_len:
        model_cfg.max_seq_len = args.knockout_seq_len

    model = DeltaKmerForMaskedLM(model_cfg, prefer_fla=not args.no_fla).to(device)
    raw_sd = ckpt_obj["model"] if isinstance(ckpt_obj, dict) and "model" in ckpt_obj else ckpt_obj
    sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[analyze:knockout] load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()

    # Build fixed validation sequences (either real held-out FASTA or synthetic)
    n_seqs = args.knockout_batches * args.knockout_batch_size
    if args.knockout_fasta:
        tok = DNATokenizer()
        allowed_chroms = (
            {
                (c.strip() if c.strip().startswith("chr") else f"chr{c.strip()}")
                for c in args.knockout_chroms.split(",")
                if c.strip()
            }
            if args.knockout_chroms
            else None
        )
        raw_seqs: list[list[int]] = []
        seq_len = args.knockout_seq_len
        for chrom, seq in iter_fasta_sequences(args.knockout_fasta):
            chrom_norm = chrom if chrom.startswith("chr") else f"chr{chrom}"
            if allowed_chroms is not None and chrom_norm not in allowed_chroms:
                continue
            for start in range(0, len(seq) - seq_len + 1, seq_len):
                sub = seq[start : start + seq_len]
                if (sub.count("N") + sub.count("n")) > 0.1 * seq_len:
                    continue
                raw_seqs.append(tok.encode(sub))
                if len(raw_seqs) >= n_seqs:
                    break
            if len(raw_seqs) >= n_seqs:
                break
        if not raw_seqs:
            raise ValueError(
                f"No valid sequences of length {seq_len} found in {args.knockout_fasta} "
                f"(chroms={args.knockout_chroms})."
            )
        source_desc = f"fasta:{args.knockout_fasta}"
    else:
        raw_seqs = generate_synthetic_dna_batch(n_seqs, args.knockout_seq_len, seed=args.knockout_seed)
        source_desc = "synthetic_motif_planted"

    fam6, _ = build_canonical_motif_sets(RAW_BIOLOGICAL_6MER_FAMILIES)
    all_bio_6mers: set[str] = set()
    for s in fam6.values():
        all_bio_6mers |= s

    # Pre-build deterministic masked batches + motif-site attribution masks
    rng = random.Random(args.knockout_seed)
    batches: list[tuple[Any, Any, Any]] = []
    total_masked = 0
    total_motif_masked = 0
    for i in range(0, len(raw_seqs), args.knockout_batch_size):
        chunk = raw_seqs[i : i + args.knockout_batch_size]
        inp_rows, lbl_rows, mot_rows = [], [], []
        for raw_ids in chunk:
            masked, labels = apply_mlm_mask_ids(raw_ids, mask_prob=args.knockout_mask_prob, rng=rng)
            mot_mask = find_motif_site_mask(raw_ids, all_bio_6mers, k=6)
            inp_rows.append(masked)
            lbl_rows.append(labels)
            mot_rows.append(mot_mask)
            for l_val, is_mot in zip(labels, mot_mask):
                if l_val != -100:
                    total_masked += 1
                    if is_mot:
                        total_motif_masked += 1
        batches.append(
            (
                torch.tensor(inp_rows, dtype=torch.long),
                torch.tensor(lbl_rows, dtype=torch.long),
                torch.tensor(mot_rows, dtype=torch.bool),
            )
        )

    def _eval_fixed_batches() -> tuple[float, float | None, float | None]:
        tot_loss_sum = 0.0
        tot_count = 0
        mot_loss_sum = 0.0
        mot_count = 0
        bg_loss_sum = 0.0
        bg_count = 0
        with torch.no_grad():
            for inp_cpu, lbl_cpu, mot_cpu in batches:
                inp = inp_cpu.to(device, non_blocking=True)
                lbl = lbl_cpu.to(device, non_blocking=True)
                mot = mot_cpu.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(inp)["logits"]  # [B, L, V]
                token_loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    lbl.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape_as(lbl)
                valid = lbl != -100
                mot_v = valid & mot
                bg_v = valid & (~mot)

                tot_loss_sum += float(token_loss[valid].sum().item())
                tot_count += int(valid.sum().item())
                if mot_v.any():
                    mot_loss_sum += float(token_loss[mot_v].sum().item())
                    mot_count += int(mot_v.sum().item())
                if bg_v.any():
                    bg_loss_sum += float(token_loss[bg_v].sum().item())
                    bg_count += int(bg_v.sum().item())
        overall = tot_loss_sum / max(1, tot_count)
        m_loss = (mot_loss_sum / mot_count) if mot_count > 0 else None
        b_loss = (bg_loss_sum / bg_count) if bg_count > 0 else None
        return overall, m_loss, b_loss

    ple_layers = [
        (idx, layer.rc_ple)
        for idx, layer in enumerate(model.backbone.layers)
        if getattr(layer, "rc_ple", None) is not None
    ]
    if not ple_layers:
        raise ValueError("Model backbone has no active RC-PLE modules to knock out.")

    intact_loss, intact_mot, intact_bg = _eval_fixed_batches()

    def _run_with_zeroed_gates(target_indices: set[int]) -> dict[str, Any]:
        saved: list[tuple[Any, Any]] = []
        try:
            with torch.no_grad():
                for idx, rc_ple in ple_layers:
                    if idx in target_indices:
                        saved.append((rc_ple.gate, rc_ple.gate.detach().clone()))
                        rc_ple.gate.zero_()
            kl, km, kb = _eval_fixed_batches()
            return compute_knockout_delta(intact_loss, kl, intact_mot, km, intact_bg, kb)
        finally:
            with torch.no_grad():
                for param, orig in saved:
                    param.copy_(orig)

    def _run_with_zeroed_k_table(k_str: str) -> dict[str, Any] | None:
        saved: list[tuple[Any, Any]] = []
        try:
            with torch.no_grad():
                for _, rc_ple in ple_layers:
                    if k_str in rc_ple.tables:
                        w = rc_ple.tables[k_str].weight
                        saved.append((w, w.detach().clone()))
                        w.zero_()
            if not saved:
                return None
            kl, km, kb = _eval_fixed_batches()
            return compute_knockout_delta(intact_loss, kl, intact_mot, km, intact_bg, kb)
        finally:
            with torch.no_grad():
                for param, orig in saved:
                    param.copy_(orig)

    all_indices = {idx for idx, _ in ple_layers}
    knockout_all = _run_with_zeroed_gates(all_indices)
    knockout_3mer = _run_with_zeroed_k_table("3")
    knockout_6mer = _run_with_zeroed_k_table("6")

    stages = partition_layer_stages(len(model.backbone.layers))
    knockout_stages = {
        sname: _run_with_zeroed_gates(set(s_idxs))
        for sname, s_idxs in stages.items()
        if s_idxs
    }

    knockout_layers = []
    for idx, _ in ple_layers:
        rec = _run_with_zeroed_gates({idx})
        rec["layer"] = idx
        knockout_layers.append(rec)

    return {
        "data_source": source_desc,
        "seq_len": args.knockout_seq_len,
        "n_sequences": len(raw_seqs),
        "n_masked_tokens": total_masked,
        "n_motif_masked_tokens": total_motif_masked,
        "device": str(device),
        "dtype": str(amp_dtype).replace("torch.", ""),
        "intact": {
            "loss": round(intact_loss, 6),
            "ppl": round(math.exp(min(intact_loss, 20.0)), 5),
            "motif_site_loss": round(intact_mot, 6) if intact_mot is not None else None,
            "bg_site_loss": round(intact_bg, 6) if intact_bg is not None else None,
        },
        "knockout_all_ple": knockout_all,
        "knockout_3mer_only": knockout_3mer,
        "knockout_6mer_only": knockout_6mer,
        "knockout_stages": knockout_stages,
        "knockout_layers": knockout_layers,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Pure-Python Dry-Run Verification (0 GPU, 0 Torch, 0 Fake Logs)
# ---------------------------------------------------------------------------

def run_dry_run_checks() -> None:
    """Verify canonical k-mer bijection, statistical tests, BH-FDR, and stage analysis in pure Python."""
    g3 = build_canonical_kmer_groups(3)
    g6 = build_canonical_kmer_groups(6)
    assert len(g3) == 32, f"Expected 32 canonical 3-mers, got {len(g3)}"
    assert len(g6) == 2080, f"Expected 2080 canonical 6-mers, got {len(g6)}"
    assert sum(len(x[2]) for x in g3) == 64
    assert sum(len(x[2]) for x in g6) == 4096

    # Verify exact hypergeometric p-value against analytical closed form:
    # Draw 2 from 10 where 3 are motifs; P(X >= 2) = C(3,2)/C(10,2) = 3/45 = 1/15
    p_exact = hypergeom_sf_exact(2, 10, 3, 2)
    assert abs(p_exact - (1.0 / 15.0)) < 1e-12, f"Hypergeom mismatch: {p_exact}"

    # Verify Mann-Whitney U on perfectly separated scores -> AUROC = 1.0
    mw = mann_whitney_u_greater([10.0, 11.0, 12.0], [1.0, 2.0, 3.0, 4.0])
    assert abs(mw["auroc"] - 1.0) < 1e-9 and mw["p_value"] < 0.05

    # Verify BH-FDR monotonicity
    q = benjamini_hochberg_fdr([0.001, 0.04, 0.50, 0.02])
    assert len(q) == 4 and q[0] <= q[3] <= q[1] <= q[2] <= 1.0

    # Verify Spearman correlation
    assert abs(spearman_rank_corr([0, 1, 2, 3], [1.0, 2.0, 4.0, 8.0]) - 1.0) < 1e-9

    # Synthetic in-memory 6-layer planted-motif test (NOT saved to experiments/logs)
    rng = random.Random(123)
    fam6, _ = build_canonical_motif_sets(RAW_BIOLOGICAL_6MER_FAMILIES)
    fam3, _ = build_canonical_motif_sets(RAW_BIOLOGICAL_3MER_FAMILIES)
    synthetic_layers = []
    for layer_idx in range(6):
        raw3 = [0.0] + [1.0 + rng.gauss(0.0, 0.05) for _ in range(64)]
        raw6 = [0.0] + [1.0 + rng.gauss(0.0, 0.05) for _ in range(4096)]
        # Plant CpG signal in early layers and TATA/splice signal in late layers
        for cname, _, kids in g3:
            if cname in fam3["cpg_3mer"] and layer_idx < 2:
                for kid in kids:
                    raw3[kid] += 1.5
        for cname, _, kids in g6:
            if cname in fam6["tata_box"] or cname in fam6["splice_donor"]:
                boost = 0.2 * layer_idx
                for kid in kids:
                    raw6[kid] += boost
        synthetic_layers.append(
            {
                "layer": layer_idx,
                "gate_stats": {"mean_abs": 0.05 + 0.01 * layer_idx, "l2": 0.5, "max_abs": 0.1, "std": 0.01},
                "raw_norms": {3: raw3, 6: raw6},
                "eff_norms": {3: raw3, 6: raw6},
            }
        )

    res = analyze_layer_tables_pure(
        synthetic_layers,
        top_k_display=5,
        enrichment_top_k_6=50,
        enrichment_top_k_3=8,
        n_perm=500,
        seed=42,
    )
    late_tata = res["stage_summary"]["late"]["kmers"]["6mer"]["motif_enrichment"]["tata_box"]
    assert late_tata["mann_whitney_auroc"] > 0.99
    assert late_tata["hypergeom_p"] < 1e-6
    assert res["depth_trends"]["6mer"]["tata_box"]["spearman_rho_vs_depth"] > 0.9

    # Verify causal knockout motif attribution & delta math in pure Python
    from deltakmer.tokenizer import DNATokenizer

    tok = DNATokenizer()
    all_bio_6: set[str] = set()
    for s in fam6.values():
        all_bio_6 |= s
    test_ids = tok.encode("GGGGGG" + "TATAAA" + "GGGGGG")
    mot_mask = find_motif_site_mask(test_ids, all_bio_6, k=6)
    assert mot_mask == [False] * 6 + [True] * 6 + [False] * 6, f"Unexpected motif mask: {mot_mask}"
    ko_delta = compute_knockout_delta(
        intact_loss=1.0,
        ko_loss=1.2,
        intact_motif_loss=0.8,
        ko_motif_loss=1.3,
        intact_bg_loss=1.05,
        ko_bg_loss=1.15,
    )
    assert abs(ko_delta["delta_loss"] - 0.2) < 1e-6
    assert abs(ko_delta["motif_vs_bg_excess_delta"] - 0.4) < 1e-6

    print(
        json.dumps(
            {
                "dry_run": "PASS",
                "canonical_3mers": len(g3),
                "canonical_6mers": len(g6),
                "n_6mer_families": len(RAW_BIOLOGICAL_6MER_FAMILIES),
                "n_3mer_families": len(RAW_BIOLOGICAL_3MER_FAMILIES),
                "planted_late_tata_auroc": late_tata["mann_whitney_auroc"],
                "planted_late_tata_hypergeom_p": late_tata["hypergeom_p"],
                "planted_tata_depth_rho": res["depth_trends"]["6mer"]["tata_box"]["spearman_rho_vs_depth"],
                "knockout_delta_check": ko_delta,
            },
            indent=2,
        )
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze learned DeltaKmer RC-PLE 3-mer & 6-mer tables for biological motif enrichment."
    )
    parser.add_argument("--ckpt", default=None, help="Path to trained DeltaKmer .pt checkpoint")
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
    parser.add_argument("--cache-dir", default="/tmp/deltakmer_ckpts", help="Cache directory for HF downloads")
    parser.add_argument("--top-k", type=int, default=20, help="Top canonical k-mers to display per layer/stage")
    parser.add_argument(
        "--enrichment-top-k-6mer",
        type=int,
        default=100,
        help="Top-K cutoff for 6-mer hypergeometric enrichment test (out of 2,080 canonical 6-mers)",
    )
    parser.add_argument(
        "--enrichment-top-k-3mer",
        type=int,
        default=8,
        help="Top-K cutoff for 3-mer hypergeometric enrichment test (out of 32 canonical 3-mers)",
    )
    parser.add_argument("--n-permutations", type=int, default=5000, help="Monte-Carlo permutations for p-values")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for permutation tests")

    # Causal RC-PLE layer-knockout evaluation options
    parser.add_argument(
        "--knockout-eval",
        action="store_true",
        help="Run causal RC-PLE layer/stage/scale knockout evaluation (MLM loss & PPL delta)",
    )
    parser.add_argument("--config", default=None, help="Fallback YAML config for --knockout-eval if ckpt lacks model_cfg")
    parser.add_argument("--knockout-fasta", default=None, help="Validation FASTA(.gz) for --knockout-eval (default: synthetic)")
    parser.add_argument("--knockout-chroms", default="chr20,chr21,chr22", help="Comma-separated held-out chroms for --knockout-fasta")
    parser.add_argument("--knockout-seq-len", type=int, default=1024, help="Sequence length (bp) for --knockout-eval")
    parser.add_argument("--knockout-batches", type=int, default=16, help="Number of fixed validation batches for --knockout-eval")
    parser.add_argument("--knockout-batch-size", type=int, default=8, help="Batch size for --knockout-eval")
    parser.add_argument("--knockout-mask-prob", type=float, default=0.15, help="MLM mask probability for --knockout-eval")
    parser.add_argument("--knockout-seed", type=int, default=42, help="Deterministic RNG seed for --knockout-eval")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="AMP precision on CUDA for --knockout-eval")
    parser.add_argument("--no-fla", action="store_true", help="Disable flash-linear-attention Triton kernel for --knockout-eval")

    parser.add_argument(
        "--out-json",
        default=str(REPO_ROOT / "experiments" / "logs" / "motif_ple.json"),
        help="Output JSON path (default: experiments/logs/motif_ple.json)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run pure-Python verification checks and exit")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run_checks()
        return

    ckpt_path = resolve_checkpoint_path(args.ckpt, args.hf_remote_file, args.hf_repo, args.cache_dir)
    meta, layer_records = extract_layer_records_from_torch_ckpt(ckpt_path)

    analysis = analyze_layer_tables_pure(
        layer_records,
        top_k_display=args.top_k,
        enrichment_top_k_6=args.enrichment_top_k_6mer,
        enrichment_top_k_3=args.enrichment_top_k_3mer,
        n_perm=args.n_permutations,
        seed=args.seed,
    )

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": meta["checkpoint"],
        "hf_remote_file": args.hf_remote_file,
        "checkpoint_step": meta["step"],
        "model_cfg": meta["model_cfg"],
        "enrichment_config": {
            "top_k_display": args.top_k,
            "enrichment_top_k_6mer": args.enrichment_top_k_6mer,
            "enrichment_top_k_3mer": args.enrichment_top_k_3mer,
            "n_permutations": args.n_permutations,
            "seed": args.seed,
        },
        **analysis,
    }

    if args.knockout_eval:
        print(f"[analyze] Running causal RC-PLE knockout evaluation on {ckpt_path}...")
        report["causal_knockout"] = run_rc_ple_knockout_eval(ckpt_path, args)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[analyze] Saved RC-PLE motif enrichment report to {out_path}")


if __name__ == "__main__":
    main()
