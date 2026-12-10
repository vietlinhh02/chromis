#!/usr/bin/env python3
"""Publication figure & LaTeX table macro generator for DeltaKmer.

Strictly enforces scientific integrity:
  - Every experimental number written to `paper/generated_tables.tex` or plotted
    in Figures 2-5 MUST originate from real JSON logs in `experiments/logs/*.json`.
  - Missing logs are never guessed or placeholder-filled with fake numbers:
    figures gracefully skip missing logs and LaTeX macros emit `\\tbd{Phase X}`.

Aligned directly with the exact JSON schemas produced by:
  - scripts/train_pretrain.py   (train_history, val_history, summary, param_counts)
  - scripts/eval_downstream.py  (suites.nt18 / suites.gb8 / suites.vep, avg_rc_flip_rate,
                                 rc_llr_max_abs_diff, --compare-json paired_bootstrap / wilcoxon_signed_rank)
  - scripts/bench_efficiency.py (results[variant][len] / records with throughput_kbp_per_sec)
  - scripts/analyze_kmer_ple.py (layers, stage_summary[early|middle|late], kmers['6mer'], causal_knockout)

Figure 1 (architecture schematic) contains no experimental metrics and can be
rendered immediately via matplotlib (PDF/PNG/SVG) or pure-Python SVG fallback.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

try:
    import numpy as np

    HAS_NUMPY = True
except Exception:
    HAS_NUMPY = False


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOGS_DIR = REPO_ROOT / "experiments" / "logs"
DEFAULT_FIGURES_DIR = REPO_ROOT / "paper" / "figures"
DEFAULT_TABLES_OUT = REPO_ROOT / "paper" / "generated_tables.tex"

# Consistent colorblind-safe Okabe-Ito palette across all figures
VARIANT_STYLES: dict[str, dict[str, Any]] = {
    "transformer": {"label": "B1: Dense-BiTransformer", "color": "#CC79A7", "marker": "s", "ls": "--"},
    "bi_ssm": {"label": "B2: Bi-SSM (Caduceus-like)", "color": "#E69F00", "marker": "^", "ls": "-."},
    "pure_deltanet": {"label": "B3: Pure-BiDeltaNet", "color": "#56B4E9", "marker": "D", "ls": ":"},
    "hybrid_no_ple": {"label": "B4: Hybrid-BiDeltaNet-SA", "color": "#009E73", "marker": "v", "ls": "-"},
    "deltakmer_input_only": {"label": "B4+: DeltaKmer (Input-Only PLE)", "color": "#D55E00", "marker": "P", "ls": "--"},
    "deltakmer": {"label": "DeltaKmer (Ours, Per-Layer RC-PLE)", "color": "#0072B2", "marker": "o", "ls": "-"},
}

VARIANT_ORDER = ["transformer", "bi_ssm", "pure_deltanet", "hybrid_no_ple", "deltakmer"]
ABLATION_ORDER = ["transformer", "bi_ssm", "pure_deltanet", "hybrid_no_ple", "deltakmer_input_only", "deltakmer"]
EFFICIENCY_LENGTHS = [1024, 4096, 16384, 32768, 65536, 131072]
VEP_LENGTHS = [1024, 4096, 16384, 32768]

NT18_CATEGORIES: dict[str, tuple[str, ...]] = {
    "histone": (
        "H2AFZ", "H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1",
        "H3K4me2", "H3K4me3", "H3K9ac", "H3K9me3", "H4K20me1",
    ),
    "promoter": ("promoter_all", "promoter_no_tata", "promoter_tata"),
    "enhancer": ("enhancers", "enhancers_types"),
    "splice": (
        "splice_sites_all",
        "splice_sites_acceptor",
        "splice_sites_donor",
        "splice_sites_acceptors",
        "splice_sites_donors",
    ),
}


def _configure_mpl_style() -> None:
    if not HAS_MATPLOTLIB:
        return
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"data": data}
    except Exception as exc:
        print(f"[make_figures] WARNING: failed to parse {path}: {exc}")
        return None


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out


def _fmt_float(val: Any, digits: int = 3, default: str = r"\tbd{Phase 4}") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return default


def _fmt_signed(val: Any, digits: int = 4, default: str = r"\tbd{Phase 4}") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f"{f:+.{digits}f}"
    except (TypeError, ValueError):
        return default


def _fmt_pct(val: Any, digits: int = 2, scale_100: bool = True, default: str = r"\tbd{Phase 4}") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        if scale_100:
            f *= 100.0
        return f"{f:.{digits}f}\\%"
    except (TypeError, ValueError):
        return default


def _fmt_sci(val: Any, default: str = r"\tbd{Phase 4}") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f"${f:.2e}$"
    except (TypeError, ValueError):
        return default


def _fmt_params_m(val: Any, default: str = r"\tbd{Phase 2}") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if f > 1e4:
            f = f / 1e6
        return f"{f:.2f}M"
    except (TypeError, ValueError):
        return default


def _fmt_tokens_b(val: Any, default: str = r"\tbd{Phase 2}") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if f >= 1e9:
            return f"{f / 1e9:.2f}B"
        if f >= 1e6:
            return f"{f / 1e6:.1f}M"
        return f"{f:.2f}B"
    except (TypeError, ValueError):
        return default


# =============================================================================
# Schema-Aware Extractors (matching train_pretrain, eval_downstream, bench, motif)
# =============================================================================


def _get_train_history(data: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("train_history", "history"):
        h = data.get(key)
        if isinstance(h, list) and h:
            return h
    return []


def _extract_last_val_ppl(train_log: dict[str, Any] | None) -> float | None:
    if not train_log:
        return None
    summary = train_log.get("summary") or {}
    for k in ("best_val_ppl", "final_val_ppl"):
        if summary.get(k) is not None:
            return float(summary[k])
        if train_log.get(k) is not None:
            return float(train_log[k])
    for key in ("val_history", "train_history", "history"):
        hist = train_log.get(key)
        if isinstance(hist, list):
            for rec in reversed(hist):
                if isinstance(rec, dict) and rec.get("val_ppl") is not None:
                    return float(rec["val_ppl"])
    return None


def _extract_tokens_seen(train_log: dict[str, Any] | None) -> float | None:
    if not train_log:
        return None
    summary = train_log.get("summary") or {}
    for k in ("total_tokens_seen", "total_tokens_bp"):
        if summary.get(k) is not None:
            return float(summary[k])
        if train_log.get(k) is not None:
            return float(train_log[k])
    return None


def _extract_throughput_kbp(train_log: dict[str, Any] | None) -> float | None:
    if not train_log:
        return None
    summary = train_log.get("summary") or {}
    for k in ("mean_kbp_per_sec", "avg_kbp_per_sec"):
        if summary.get(k) is not None:
            return float(summary[k])
        if train_log.get(k) is not None:
            return float(train_log[k])
    hist = _get_train_history(train_log)
    vals = [float(r["kbp_per_sec"]) for r in hist if isinstance(r, dict) and "kbp_per_sec" in r]
    if vals:
        return sum(vals[-5:]) / len(vals[-5:])
    return None


def _extract_suite_metrics(eval_log: dict[str, Any] | None, suite_name: str) -> dict[str, Any]:
    if not eval_log:
        return {}
    suites = eval_log.get("suites")
    if isinstance(suites, dict) and isinstance(suites.get(suite_name), dict):
        return suites[suite_name]
    return eval_log


def _extract_classification_avg(eval_log: dict[str, Any] | None, suite_name: str, metric: str) -> float | None:
    suite = _extract_suite_metrics(eval_log, suite_name)
    if not suite:
        return None
    agg = suite.get("aggregate") or {}
    for mode in ("finetune", "linear_probe"):
        mblock = agg.get(mode)
        if isinstance(mblock, dict) and mblock.get(f"avg_{metric}") is not None:
            return float(mblock[f"avg_{metric}"])
    for k in (f"macro_avg_{metric}", f"avg_{metric}"):
        if suite.get(k) is not None:
            return float(suite[k])
    return None


def _extract_nt18_category_means(eval_log: dict[str, Any] | None) -> dict[str, float]:
    suite = _extract_suite_metrics(eval_log, "nt18")
    if not suite:
        return {}
    if isinstance(suite.get("category_means"), dict):
        return {k: float(v) for k, v in suite["category_means"].items() if v is not None}
    tasks = suite.get("tasks") or {}
    if not isinstance(tasks, dict):
        return {}
    out: dict[str, float] = {}
    for cat, task_names in NT18_CATEGORIES.items():
        vals: list[float] = []
        seen_tasks: set[str] = set()
        for t in task_names:
            if t in seen_tasks or t not in tasks:
                continue
            tentry = tasks.get(t)
            if not isinstance(tentry, dict):
                continue
            for mode in ("finetune", "linear_probe"):
                m = ((tentry.get(mode) or {}).get("summary") or {}).get("mcc")
                if isinstance(m, dict) and m.get("mean") is not None:
                    vals.append(float(m["mean"]))
                    seen_tasks.add(t)
                    break
        if vals:
            out[cat] = sum(vals) / len(vals)
    return out


def _extract_vep_by_length(eval_log: dict[str, Any] | None) -> dict[int, dict[str, Any]]:
    suite = _extract_suite_metrics(eval_log, "vep")
    if not suite:
        return {}
    for key in ("by_context_len", "by_context_length", "results_by_length"):
        if isinstance(suite.get(key), dict):
            return {
                int(k): (v if isinstance(v, dict) else {"auroc": v})
                for k, v in suite[key].items()
            }
    tasks = suite.get("tasks") or {}
    if not isinstance(tasks, dict):
        return {}
    acc: dict[int, list[float]] = {}
    rc_diffs: dict[int, list[float]] = {}
    oom_lens: set[int] = set()
    max_len_exceeded: set[int] = set()
    for tentry in tasks.values():
        if not isinstance(tentry, dict):
            continue
        by_len = tentry.get("by_context_len") or {}
        for k, rec in by_len.items():
            slen = int(k)
            if isinstance(rec, dict) and (rec.get("oom") or rec.get("exceeds_max_len")):
                if rec.get("exceeds_max_len"):
                    max_len_exceeded.add(slen)
                else:
                    oom_lens.add(slen)
            elif isinstance(rec, dict) and rec.get("auroc") is not None:
                acc.setdefault(slen, []).append(float(rec["auroc"]))
                if rec.get("rc_llr_max_abs_diff") is not None:
                    rc_diffs.setdefault(slen, []).append(float(rec["rc_llr_max_abs_diff"]))
    out: dict[int, dict[str, Any]] = {}
    for slen in set(acc.keys()) | oom_lens | max_len_exceeded:
        if slen in acc:
            entry: dict[str, Any] = {
                "auroc": sum(acc[slen]) / len(acc[slen]),
                "oom": False,
                "partial_oom": slen in oom_lens,
                "partial_max_len": slen in max_len_exceeded,
            }
            if slen in rc_diffs:
                entry["rc_llr_max_abs_diff"] = max(rc_diffs[slen])
            out[slen] = entry
        elif slen in max_len_exceeded:
            out[slen] = {"oom": True, "exceeds_max_len": True}
        else:
            out[slen] = {"oom": True}
    return out


def _extract_vep_max_rc_diff(eval_log: dict[str, Any] | None) -> float | None:
    by_len = _extract_vep_by_length(eval_log)
    diffs = [
        float(rec["rc_llr_max_abs_diff"])
        for rec in by_len.values()
        if isinstance(rec, dict) and rec.get("rc_llr_max_abs_diff") is not None
    ]
    return max(diffs) if diffs else None


def _extract_vep_probe_task(probe_log: dict[str, Any] | None, task_name: str) -> dict[int, dict[str, Any]]:
    """Parse tasks.<task_name>.by_length from scripts/eval_vep_probe.py JSON output."""
    if not probe_log:
        return {}
    tasks = probe_log.get("tasks")
    if not isinstance(tasks, dict):
        return {}
    trec = tasks.get(task_name)
    if not isinstance(trec, dict):
        return {}
    by_len = trec.get("by_length")
    if not isinstance(by_len, dict):
        return {}
    out: dict[int, dict[str, Any]] = {}
    for k, rec in by_len.items():
        if not isinstance(rec, dict):
            continue
        slen = int(k)
        if rec.get("exceeds_max_len"):
            out[slen] = {"oom": True, "exceeds_max_len": True}
        elif rec.get("oom"):
            out[slen] = {"oom": True, "exceeds_max_len": False}
        else:
            summ = rec.get("summary") or {}
            out[slen] = {
                "oom": False,
                "exceeds_max_len": False,
                "auroc": (summ.get("auroc") or {}).get("mean"),
                "auprc": (summ.get("auprc") or {}).get("mean"),
                "rc_flip_rate": (summ.get("rc_flip_rate") or {}).get("mean"),
                "rc_prob_max_abs_diff": (summ.get("rc_prob_max_abs_diff") or {}).get("mean"),
                "tss_bin_summary": rec.get("tss_bin_summary") or {},
            }
    return out


def _parse_efficiency_log(data: dict[str, Any]) -> dict[str, dict[int, dict[str, Any]]]:
    out: dict[str, dict[int, dict[str, Any]]] = {}
    records = data.get("results") or data.get("records") or data.get("benchmarks")
    if isinstance(records, dict):
        for var, vmap in records.items():
            if isinstance(vmap, dict):
                for slen, rec in vmap.items():
                    if isinstance(rec, dict):
                        out.setdefault(str(var), {})[int(slen)] = rec
    elif isinstance(records, list):
        for rec in records:
            if not isinstance(rec, dict):
                continue
            var = rec.get("variant")
            slen = rec.get("seq_len") or rec.get("length")
            if var and slen is not None:
                out.setdefault(str(var), {})[int(slen)] = rec
    return out


def _get_eff_kbp(rec: dict[str, Any]) -> float | None:
    for k in ("throughput_kbp_per_sec", "throughput_kbp_s", "kbp_per_sec"):
        if rec.get(k) is not None:
            return float(rec[k])
    for k in ("throughput_bp_per_sec", "throughput_bp_s", "bp_per_sec"):
        if rec.get(k) is not None:
            return float(rec[k]) / 1000.0
    return None


# =============================================================================
# Figure 1: Architecture Comparison Schematic (matplotlib + pure-Python SVG)
# =============================================================================


def _generate_fig1_svg(out_path: Path) -> None:
    W, H = 1120, 480

    def esc(s: str) -> str:
        return html.escape(s, quote=True)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '  <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#334155"/>',
        "  </marker>",
        '  <marker id="arrowBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0369A1"/>',
        "  </marker>",
        '  <marker id="arrowTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0F766E"/>',
        "  </marker>",
        "</defs>",
        "<style>",
        '  .title { font: 700 13.5px "DejaVu Sans", Arial, sans-serif; fill: #0F172A; }',
        '  .subtitle { font: 600 11px "DejaVu Sans", Arial, sans-serif; fill: #475569; }',
        '  .box-t { font: 700 11px "DejaVu Sans", Arial, sans-serif; fill: #0F172A; }',
        '  .box-s { font: 400 9.5px "DejaVu Sans", Arial, sans-serif; fill: #334155; }',
        '  .badge { font: 700 9.5px "DejaVu Sans", Arial, sans-serif; fill: #FFFFFF; }',
        '  .mono { font: 600 10px "DejaVu Sans Mono", monospace; fill: #1E293B; }',
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    def panel(x: float, y: float, w: float, h: float, title: str, subtitle: str, stroke: str, bg: str) -> None:
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{bg}" stroke="{stroke}" stroke-width="1.6"/>'
        )
        parts.append(f'<text x="{x + 14}" y="{y + 24}" class="title">{esc(title)}</text>')
        parts.append(f'<text x="{x + 14}" y="{y + 41}" class="subtitle">{esc(subtitle)}</text>')

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        line1: str,
        line2: str = "",
        fill: str = "#F8FAFC",
        stroke: str = "#64748B",
        stroke_w: float = 1.3,
    ) -> None:
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w}"/>'
        )
        if line2:
            parts.append(
                f'<text x="{x + w / 2}" y="{y + h / 2 - 4}" text-anchor="middle" class="box-t">{esc(line1)}</text>'
            )
            parts.append(
                f'<text x="{x + w / 2}" y="{y + h / 2 + 11}" text-anchor="middle" class="box-s">{esc(line2)}</text>'
            )
        elif line1:
            parts.append(
                f'<text x="{x + w / 2}" y="{y + h / 2 + 4}" text-anchor="middle" class="box-t">{esc(line1)}</text>'
            )

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155", marker: str = "arrow") -> None:
        parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.5" marker-end="url(#{marker})"/>'
        )

    panel(16, 16, 240, 448, "(a) Dense Transformer", "O(L²) memory & compute", "#CBD5E1", "#F8FAFC")
    box(38, 386, 196, 42, "DNA Input (k-mer / BPE)", "Broken SNV & RC alignment", "#F1F5F9", "#94A3B8")
    arrow(136, 386, 136, 354)
    box(38, 294, 196, 58, "Full Self-Attention", "All-to-all QK^T matrix", "#FCE7F3", "#BE185D")
    arrow(136, 294, 136, 262)
    box(38, 204, 196, 56, "Feed-Forward (SwiGLU)", "× N Transformer layers", "#F1F5F9", "#64748B")
    arrow(136, 204, 136, 172)
    box(38, 126, 196, 44, "Post-hoc RC Averaging", "2× inference cost", "#FEF3C7", "#B45309")
    parts.append('<rect x="38" y="64" width="196" height="44" rx="6" fill="#FEE2E2" stroke="#DC2626" stroke-width="1.2"/>')
    parts.append('<text x="136" y="83" text-anchor="middle" class="box-t" fill="#991B1B">Bottleneck:</text>')
    parts.append('<text x="136" y="99" text-anchor="middle" class="box-s" fill="#991B1B">OOMs at long genomic contexts</text>')

    panel(272, 16, 240, 448, "(b) Pure Bi-SSM (Caduceus)", "O(L) decaying recurrent state", "#CBD5E1", "#F8FAFC")
    box(294, 386, 196, 42, "Single-Base RC Streams", "H(+) and H(-) paired", "#FEF9C3", "#CA8A04")
    arrow(392, 386, 392, 354)
    box(294, 294, 196, 58, "Bi-Mamba2 / Bi-SSM", "Fixed state h_t = A h_{t-1} + Bx", "#FFEDD5", "#C2410C")
    arrow(392, 294, 392, 262)
    box(294, 204, 196, 56, "All Layers Pure SSM", "No sparse global lookup", "#F1F5F9", "#64748B")
    arrow(392, 204, 392, 172)
    box(294, 126, 196, 44, "Exact RC Equivariance", "Zero-cost symmetry", "#DCFCE7", "#15803D")
    parts.append('<rect x="294" y="64" width="196" height="44" rx="6" fill="#FEF3C7" stroke="#D97706" stroke-width="1.2"/>')
    parts.append('<text x="392" y="83" text-anchor="middle" class="box-t" fill="#92400E">Limitation:</text>')
    parts.append('<text x="392" y="99" text-anchor="middle" class="box-s" fill="#92400E">State compression blurs motifs</text>')

    panel(
        528,
        16,
        576,
        448,
        "(c) DeltaKmer (Ours): 3:1 Bi-GDN + Bi-BSA + Leak-Free RC-PLE",
        "Exact RC equivariance | O(L) linear-sparse scaling | Collision-free 3-mer & 6-mer tables",
        "#0284C7",
        "#F0F9FF",
    )

    box(548, 398, 255, 48, "1-bp Paired-Strand Embedding", "H(+) = E(x),   H(-) = E(comp(x))", "#E0F2FE", "#0284C7", 1.5)
    box(
        822,
        398,
        262,
        48,
        "Leak-Free RC-PLE Cache (k ∈ {3, 6})",
        "4³=64 & 4⁶=4096 exact base-4; MASK→0",
        "#CCFBF1",
        "#0D9488",
        1.5,
    )

    parts.append(
        '<rect x="548" y="136" width="536" height="240" rx="8" fill="#FFFFFF" stroke="#0369A1" stroke-width="1.4" stroke-dasharray="6,4"/>'
    )
    parts.append('<rect x="560" y="124" width="246" height="22" rx="4" fill="#0369A1"/>')
    parts.append('<text x="683" y="139" text-anchor="middle" class="badge">3:1 Macro-Block (repeated N/4 times)</text>')

    box(
        566,
        294,
        262,
        66,
        "3× Bi-Gated DeltaNet (Bi-GDN)",
        "5'→3' & 3'→5' delta rule + RCLinear + RCSwiGLU",
        "#DBEAFE",
        "#1D4ED8",
        1.5,
    )
    arrow(697, 294, 697, 254, "#0369A1", "arrowBlue")
    box(
        566,
        186,
        262,
        66,
        "1× Bi-Block-Sparse Attn (Bi-BSA)",
        "Local ±1 + Top-K global blocks (B=64, RoPE)",
        "#EDE9FE",
        "#6D28D9",
        1.5,
    )
    parts.append('<text x="697" y="172" text-anchor="middle" class="mono">O(L·K·d) memory | O(L·K·B·d) compute</text>')

    box(856, 204, 212, 142, "", "", "#F0FDFA", "#0F766E", 1.5)
    parts.append('<text x="962" y="226" text-anchor="middle" class="box-t" fill="#115E59">Per-Layer RC-PLE (Layer ℓ)</text>')
    parts.append('<text x="962" y="246" text-anchor="middle" class="mono">k=3: centered [i-1, i+1]</text>')
    parts.append('<text x="962" y="263" text-anchor="middle" class="mono">k=6: ½(L-shift + R-shift)</text>')
    parts.append('<text x="962" y="285" text-anchor="middle" class="box-s">ΔH(+) = γ_ℓ ⊙ W_ℓ Σ_k E_{ℓ,k}(m)</text>')
    parts.append('<text x="962" y="302" text-anchor="middle" class="box-s">ΔH(-) = γ_ℓ ⊙ W_ℓ Σ_k E_{ℓ,k}(rc(m))</text>')
    parts.append('<rect x="872" y="314" width="180" height="22" rx="4" fill="#0F766E"/>')
    parts.append('<text x="962" y="329" text-anchor="middle" class="badge">Zero MLM Target Leakage</text>')

    arrow(675, 398, 675, 362, "#0369A1", "arrowBlue")
    arrow(962, 398, 962, 348, "#0F766E", "arrowTeal")
    arrow(856, 326, 830, 326, "#0F766E", "arrowTeal")
    arrow(856, 224, 830, 224, "#0F766E", "arrowTeal")

    arrow(697, 136, 697, 112, "#0369A1", "arrowBlue")
    box(548, 62, 262, 48, "RC-Equivariant MLM Head", "z = ½(W H(+) + Π_τ(W H(-)))", "#DCFCE7", "#15803D", 1.4)
    box(822, 62, 262, 48, "RC-Invariant Classifier Head", "Pool(½(H(+) + H(-))) → MLP", "#DCFCE7", "#15803D", 1.4)
    parts.append(
        '<path d="M 697 124 L 953 124 L 953 112" fill="none" stroke="#0369A1" stroke-width="1.5" marker-end="url(#arrowBlue)"/>'
    )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _generate_fig1_matplotlib(out_dir: Path, formats: list[str]) -> list[Path]:
    _configure_mpl_style()
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def add_panel(x: float, y: float, w: float, h: float, title: str, sub: str, ec: str, fc: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", linewidth=1.4, edgecolor=ec, facecolor=fc
        )
        ax.add_patch(rect)
        ax.text(x + 1.4, y + h - 2.3, title, fontsize=9.5, fontweight="bold", color="#0F172A", va="top")
        ax.text(x + 1.4, y + h - 4.3, sub, fontsize=7.8, fontweight="semibold", color="#475569", va="top")

    def add_box(x: float, y: float, w: float, h: float, t1: str, t2: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6", linewidth=1.2, edgecolor=ec, facecolor=fc
        )
        ax.add_patch(rect)
        if t2:
            ax.text(x + w / 2, y + h * 0.63, t1, fontsize=8.0, fontweight="bold", color="#0F172A", ha="center", va="center")
            ax.text(x + w / 2, y + h * 0.30, t2, fontsize=6.9, color="#334155", ha="center", va="center")
        else:
            ax.text(x + w / 2, y + h * 0.50, t1, fontsize=8.0, fontweight="bold", color="#0F172A", ha="center", va="center")

    def add_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3))

    add_panel(1.5, 1.5, 24.0, 45.0, "(a) Dense Transformer", "O(L²) memory & compute", "#CBD5E1", "#F8FAFC")
    add_box(3.5, 4.5, 20.0, 4.5, "DNA Input (k-mer / BPE)", "Broken SNV & RC alignment", "#F1F5F9", "#94A3B8")
    add_arrow(13.5, 9.2, 13.5, 12.2)
    add_box(3.5, 12.5, 20.0, 6.0, "Full Self-Attention", "All-to-all QK^T matrix", "#FCE7F3", "#BE185D")
    add_arrow(13.5, 18.7, 13.5, 21.7)
    add_box(3.5, 22.0, 20.0, 5.5, "Feed-Forward (SwiGLU)", "× N Transformer layers", "#F1F5F9", "#64748B")
    add_arrow(13.5, 27.7, 13.5, 30.7)
    add_box(3.5, 31.0, 20.0, 4.5, "Post-hoc RC Averaging", "2× inference cost", "#FEF3C7", "#B45309")
    add_box(3.5, 36.8, 20.0, 4.2, "Bottleneck: OOMs at", "long genomic contexts", "#FEE2E2", "#DC2626")

    add_panel(27.0, 1.5, 24.0, 45.0, "(b) Pure Bi-SSM (Caduceus)", "O(L) decaying state", "#CBD5E1", "#F8FAFC")
    add_box(29.0, 4.5, 20.0, 4.5, "Single-Base RC Streams", "Paired H(+) and H(-)", "#FEF9C3", "#CA8A04")
    add_arrow(39.0, 9.2, 39.0, 12.2)
    add_box(29.0, 12.5, 20.0, 6.0, "Bi-Mamba2 / Bi-SSM", "Fixed state h_t = A h_{t-1} + Bx", "#FFEDD5", "#C2410C")
    add_arrow(39.0, 18.7, 39.0, 21.7)
    add_box(29.0, 22.0, 20.0, 5.5, "All Layers Pure SSM", "No sparse global lookup", "#F1F5F9", "#64748B")
    add_arrow(39.0, 27.7, 39.0, 30.7)
    add_box(29.0, 31.0, 20.0, 4.5, "Exact RC Equivariance", "Zero-cost symmetry", "#DCFCE7", "#15803D")
    add_box(29.0, 36.8, 20.0, 4.2, "Limitation: State decay", "blurs distant motif recall", "#FEF3C7", "#D97706")

    add_panel(
        52.5, 1.5, 58.0, 45.0,
        "(c) DeltaKmer (Ours): 3:1 Bi-GDN + Bi-BSA + RC-PLE",
        "Exact RC equivariance | O(L) linear-sparse | Collision-free 3-mer & 6-mer tables",
        "#0284C7", "#F0F9FF",
    )
    add_box(54.5, 4.0, 25.5, 4.6, "1-bp Paired-Strand Emb", "H(+) = E(x), H(-) = E(comp(x))", "#E0F2FE", "#0284C7")
    add_box(82.0, 4.0, 26.5, 4.6, "Leak-Free RC-PLE Cache", "4³=64 & 4⁶=4096 exact; MASK→0", "#CCFBF1", "#0D9488")

    frame = mpatches.FancyBboxPatch(
        (54.5, 11.0), 54.0, 23.0, boxstyle="round,pad=0.2,rounding_size=0.8",
        linewidth=1.3, linestyle="--", edgecolor="#0369A1", facecolor="#FFFFFF",
    )
    ax.add_patch(frame)
    ax.text(68.0, 34.4, "3:1 Macro-Block (× N/4)", fontsize=7.8, fontweight="bold", color="#FFFFFF",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.3", fc="#0369A1", ec="none"))

    add_box(56.5, 12.5, 26.0, 6.5, "3× Bi-Gated DeltaNet", "5'→3' & 3'→5' delta rule + RCLinear", "#DBEAFE", "#1D4ED8")
    add_arrow(69.5, 19.2, 69.5, 22.8, "#0369A1")
    add_box(56.5, 23.0, 26.0, 6.5, "1× Bi-Block-Sparse Attn", "Local ±1 + Top-K global (B=64, RoPE)", "#EDE9FE", "#6D28D9")
    ax.text(69.5, 31.3, "O(L·K·d) mem | O(L·K·B·d) compute", fontsize=7.0, family="monospace", ha="center", color="#1E293B")

    add_box(
        85.5, 13.5, 21.5, 15.0,
        "Per-Layer RC-PLE (ℓ)",
        "k=3 centered; k=6 ½(L+R)\nΔH(+) = γ_ℓ⊙W_ℓ ΣE(m)\nΔH(-) = γ_ℓ⊙W_ℓ ΣE(rc(m))\nZero MLM leakage",
        "#F0FDFA", "#0F766E",
    )
    add_arrow(67.2, 8.8, 67.2, 12.3, "#0369A1")
    add_arrow(96.0, 8.8, 96.0, 13.3, "#0F766E")
    add_arrow(85.3, 16.0, 82.7, 16.0, "#0F766E")
    add_arrow(85.3, 26.0, 82.7, 26.0, "#0F766E")

    add_box(54.5, 36.8, 25.5, 4.5, "RC-Equivariant MLM Head", "z = ½(W H(+) + Π_τ(W H(-)))", "#DCFCE7", "#15803D")
    add_box(82.0, 36.8, 26.5, 4.5, "RC-Invariant Classifier", "Pool(½(H(+) + H(-))) → MLP", "#DCFCE7", "#15803D")
    add_arrow(69.5, 34.2, 69.5, 36.6, "#0369A1")
    ax.plot([69.5, 95.2], [35.3, 35.3], color="#0369A1", lw=1.3)
    add_arrow(95.2, 35.3, 95.2, 36.6, "#0369A1")

    saved: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        p = out_dir / f"fig1_architecture.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


def make_fig1(figures_dir: Path, formats: list[str]) -> list[Path]:
    if HAS_MATPLOTLIB:
        return _generate_fig1_matplotlib(figures_dir, formats)
    svg_path = figures_dir / "fig1_architecture.svg"
    _generate_fig1_svg(svg_path)
    return [svg_path]


# =============================================================================
# Figure 2: Pretraining Curves
# =============================================================================


def _load_train_logs(logs_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    logs: list[tuple[Path, dict[str, Any]]] = []
    for pattern in ("train_*.json", "ablation_*.json", "phase0_smoke.json"):
        for p in sorted(logs_dir.glob(pattern)):
            data = _read_json(p)
            if data and _get_train_history(data):
                logs.append((p, data))
    return logs


def make_fig2(logs_dir: Path, figures_dir: Path, formats: list[str]) -> list[Path]:
    if not HAS_MATPLOTLIB:
        print("[make_figures] Fig 2 skipped (matplotlib not installed).")
        return []
    logs = _load_train_logs(logs_dir)
    if not logs:
        print("[make_figures] Fig 2 skipped (no training logs in experiments/logs/).")
        return []

    _configure_mpl_style()
    fig, (ax_loss, ax_ppl) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    plotted = 0
    for path, data in logs:
        mcfg = data.get("model_cfg") or {}
        variant = data.get("variant") or mcfg.get("variant", path.stem)
        if variant == "deltakmer" and mcfg.get("ple_injection_mode") == "input_only":
            variant = "deltakmer_input_only"
        style = VARIANT_STYLES.get(
            variant, {"label": data.get("run_name") or data.get("experiment_name") or path.stem, "color": None, "ls": "-"}
        )
        hist = _get_train_history(data)
        steps = [h["step"] for h in hist if "step" in h and "train_loss" in h]
        losses = [h["train_loss"] for h in hist if "step" in h and "train_loss" in h]
        ppls = [h.get("train_ppl", math.exp(min(h["train_loss"], 20.0))) for h in hist if "step" in h and "train_loss" in h]
        if not steps:
            continue
        ax_loss.plot(steps, losses, label=style["label"], color=style["color"], linestyle=style["ls"], lw=1.8)
        ax_ppl.plot(steps, ppls, label=style["label"], color=style["color"], linestyle=style["ls"], lw=1.8)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("[make_figures] Fig 2 skipped (no valid step/train_loss entries).")
        return []

    ax_loss.set_title("(a) Pretraining MLM Loss")
    ax_loss.set_xlabel("Optimization Step")
    ax_loss.set_ylabel("Cross-Entropy Loss (nats)")
    ax_ppl.set_title("(b) Pretraining Perplexity")
    ax_ppl.set_xlabel("Optimization Step")
    ax_ppl.set_ylabel("Perplexity (exp(loss))")
    ax_ppl.legend(frameon=False, loc="upper right")

    saved: list[Path] = []
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        p = figures_dir / f"fig2_pretraining_curves.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Figure 3: Efficiency Scaling 1k -> 131k bp
# =============================================================================


def make_fig3(logs_dir: Path, figures_dir: Path, formats: list[str]) -> list[Path]:
    if not HAS_MATPLOTLIB:
        print("[make_figures] Fig 3 skipped (matplotlib not installed).")
        return []
    raw = _read_json(logs_dir / "bench_efficiency_gc.json") or _read_json(logs_dir / "bench_efficiency.json")
    if not raw:
        print("[make_figures] Fig 3 skipped (experiments/logs/bench_efficiency[_gc].json missing).")
        return []
    parsed = _parse_efficiency_log(raw)
    if not parsed:
        print("[make_figures] Fig 3 skipped (no records in bench_efficiency.json).")
        return []

    _configure_mpl_style()
    fig, (ax_thr, ax_mem) = plt.subplots(1, 2, figsize=(9.4, 3.7))

    for var in VARIANT_ORDER:
        if var not in parsed:
            continue
        style = VARIANT_STYLES[var]
        xs_ok, thr_ok, mem_ok, xs_oom = [], [], [], []
        for slen in sorted(parsed[var]):
            rec = parsed[var][slen]
            if rec.get("oom"):
                xs_oom.append(slen)
            else:
                kbp_s = _get_eff_kbp(rec)
                vram = rec.get("peak_vram_gb") or rec.get("peak_memory_gb")
                if kbp_s is not None and vram is not None:
                    xs_ok.append(slen)
                    thr_ok.append(float(kbp_s))
                    mem_ok.append(float(vram))
        if xs_ok:
            ax_thr.plot(
                xs_ok, thr_ok, label=style["label"], color=style["color"],
                marker=style["marker"], linestyle=style["ls"], lw=1.8, markersize=5,
            )
            ax_mem.plot(
                xs_ok, mem_ok, label=style["label"], color=style["color"],
                marker=style["marker"], linestyle=style["ls"], lw=1.8, markersize=5,
            )
        if xs_oom:
            oom_y = max(mem_ok) * 1.12 if mem_ok else 40.0
            ax_mem.scatter(xs_oom, [oom_y] * len(xs_oom), marker="x", s=55, color="#DC2626", zorder=6)

    for ax in (ax_thr, ax_mem):
        ax.set_xscale("log", base=2)
        ax.set_xticks(EFFICIENCY_LENGTHS)
        ax.set_xticklabels(["1k", "4k", "16k", "32k", "64k", "131k"])
        ax.set_xlabel("Sequence Length (bp)")

    ax_thr.set_title("(a) Training Throughput (Fwd+Bwd)")
    ax_thr.set_ylabel("Throughput (kbp / sec)")
    ax_mem.set_title("(b) Peak CUDA Memory Scaling")
    ax_mem.set_ylabel("Peak VRAM (GB)")
    ax_mem.legend(frameon=False, loc="upper left")

    saved: list[Path] = []
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        p = figures_dir / f"fig3_efficiency_scaling.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Figure 4: Downstream Benchmarks (NT-18, GB-8, Long-Range VEP)
# =============================================================================


def make_fig4(logs_dir: Path, figures_dir: Path, formats: list[str]) -> list[Path]:
    if not HAS_MATPLOTLIB:
        print("[make_figures] Fig 4 skipped (matplotlib not installed).")
        return []
    eval_files = sorted(logs_dir.glob("eval_*.json"))
    if not eval_files:
        print("[make_figures] Fig 4 skipped (no experiments/logs/eval_*.json yet).")
        return []

    _configure_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))

    nt_labels, nt_scores = [], []
    gb_labels, gb_scores = [], []
    vep_curves: list[tuple[str, list[int], list[float]]] = []

    for p in eval_files:
        if "pos_ctrl" in p.stem or "chr22_mlm" in p.stem or "vep_probe" in p.stem:
            continue
        d = _read_json(p)
        if not d:
            continue
        name = d.get("name") or p.stem.replace("eval_", "")
        mcc = _extract_classification_avg(d, "nt18", "mcc")
        if mcc is not None:
            nt_labels.append(name)
            nt_scores.append(mcc)
        acc = _extract_classification_avg(d, "gb8", "accuracy")
        if acc is not None:
            gb_labels.append(name)
            gb_scores.append(acc)
        vep_map = _extract_vep_by_length(d)
        xs = [k for k in VEP_LENGTHS if k in vep_map and not vep_map[k].get("oom") and vep_map[k].get("auroc") is not None]
        if xs:
            vep_curves.append((name, xs, [float(vep_map[k]["auroc"]) for k in xs]))

    if not (nt_scores or gb_scores or vep_curves):
        plt.close(fig)
        print("[make_figures] Fig 4 skipped (eval_*.json files contain no plottable NT-18/GB-8/VEP metrics).")
        return []

    axes[0].set_title("(a) Nucleotide Transformer (18 Tasks)")
    if nt_scores:
        axes[0].bar(range(len(nt_labels)), nt_scores, color="#0072B2")
        axes[0].set_xticks(range(len(nt_labels)))
        axes[0].set_xticklabels(nt_labels, rotation=25, ha="right")
        axes[0].set_ylabel("Mean MCC")
    else:
        axes[0].text(0.5, 0.5, "Pending Phase 4", ha="center", va="center", transform=axes[0].transAxes)

    axes[1].set_title("(b) Genomic Benchmarks (8 Tasks)")
    if gb_scores:
        axes[1].bar(range(len(gb_labels)), gb_scores, color="#009E73")
        axes[1].set_xticks(range(len(gb_labels)))
        axes[1].set_xticklabels(gb_labels, rotation=25, ha="right")
        axes[1].set_ylabel("Mean Top-1 Accuracy")
    else:
        axes[1].text(0.5, 0.5, "Pending Phase 4", ha="center", va="center", transform=axes[1].transAxes)

    axes[2].set_title("(c) Long-Range VEP (Zero-Shot LLR)")
    if vep_curves:
        for name, xs, ys in vep_curves:
            axes[2].plot(xs, ys, marker="o", lw=1.8, label=name)
        axes[2].set_xscale("log", base=2)
        axes[2].set_xticks(VEP_LENGTHS)
        axes[2].set_xticklabels(["1k", "4k", "16k", "32k"])
        axes[2].set_xlabel("Context Length (bp)")
        axes[2].set_ylabel("AUROC")
        axes[2].legend(frameon=False)
    else:
        axes[2].text(0.5, 0.5, "Pending Phase 4", ha="center", va="center", transform=axes[2].transAxes)

    saved: list[Path] = []
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        p = figures_dir / f"fig4_downstream_benchmarks.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Figure 5: RC-PLE Gate Depth, Motif Enrichment Heatmap & Causal Layer Knockout
# =============================================================================


def make_fig5(logs_dir: Path, figures_dir: Path, formats: list[str]) -> list[Path]:
    if not HAS_MATPLOTLIB:
        print("[make_figures] Fig 5 skipped (matplotlib not installed).")
        return []
    data = _find_first_json(logs_dir, ["motif_60m_chr22.json", "motif_ple.json", "motif_deltakmer_60m.json"])
    if not data or not isinstance(data.get("layers"), list) or not data["layers"]:
        print("[make_figures] Fig 5 skipped (experiments/logs/motif_60m_chr22.json / motif_ple.json missing).")
        return []

    _configure_mpl_style()
    layers = data["layers"]
    layer_ids = [int(x.get("layer", i)) for i, x in enumerate(layers)]
    gate_abs: list[float] = []
    for x in layers:
        g = x.get("gate") or x.get("gate_stats") or {}
        val = g.get("mean_abs") if isinstance(g, dict) else None
        if val is None:
            val = x.get("gate_mean_abs", 0.0)
        gate_abs.append(float(val))

    row_specs: list[tuple[str, str, str]] = []
    for entry in layers:
        enr3 = ((entry.get("kmers") or {}).get("3mer") or {}).get("motif_enrichment") or {}
        if "cpg_3mer" in enr3 and not any(r[0] == "3mer" and r[1] == "cpg_3mer" for r in row_specs):
            row_specs.append(("3mer", "cpg_3mer", "cpg_3mer (3-mer)"))
        enr6 = ((entry.get("kmers") or {}).get("6mer") or {}).get("motif_enrichment") or {}
        for fam in enr6:
            if fam != "all_biological_motifs" and not any(r[0] == "6mer" and r[1] == fam for r in row_specs):
                row_specs.append(("6mer", fam, fam))

    ko_block = data.get("causal_knockout") or {}
    ko_layers = ko_block.get("knockout_layers") if isinstance(ko_block.get("knockout_layers"), list) else []

    if ko_layers:
        fig, (ax_gate, ax_heat, ax_ko) = plt.subplots(
            1, 3, figsize=(13.2, 3.8), gridspec_kw={"width_ratios": [0.95, 1.35, 1.15]}
        )
    else:
        fig, (ax_gate, ax_heat) = plt.subplots(1, 2, figsize=(9.8, 3.8), gridspec_kw={"width_ratios": [1, 1.45]})
        ax_ko = None

    # Panel (a): Gate magnitude vs depth
    ax_gate.plot(layer_ids, gate_abs, marker="o", color="#0072B2", lw=2.0)
    ax_gate.set_title("(a) RC-PLE Gate Magnitude vs. Depth")
    ax_gate.set_xlabel("Layer Index $\\ell$")
    ax_gate.set_ylabel("Mean $|\\gamma_\\ell|$")

    # Panel (b): Multi-scale (3-mer CpG & 6-mer motif family) enrichment heatmap
    if row_specs and HAS_NUMPY:
        mat = np.zeros((len(row_specs), len(layer_ids)), dtype=float)
        for j, entry in enumerate(layers):
            km = entry.get("kmers") or {}
            for i, (kscale, fam, _) in enumerate(row_specs):
                enr = (km.get(kscale) or {}).get("motif_enrichment") or {}
                frec = enr.get(fam) or {}
                z_val = frec.get("mean_zscore")
                if z_val is None:
                    z_val = frec.get("fold_enrichment", 0.0)
                mat[i, j] = float(z_val)
        vlim = max(1.0, float(np.max(np.abs(mat))))
        im = ax_heat.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        ax_heat.set_yticks(range(len(row_specs)))
        ax_heat.set_yticklabels([r[2] for r in row_specs], fontsize=7.5)
        ax_heat.set_xticks(range(len(layer_ids)))
        ax_heat.set_xticklabels([str(i) for i in layer_ids], fontsize=7.5)
        ax_heat.set_xlabel("Layer Index $\\ell$")
        ax_heat.set_title("(b) Motif Family Enrichment by Depth")
        fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04, label="Mean Z-Score")
    else:
        ax_heat.text(0.5, 0.5, "No motif enrichment matrix in log", ha="center", va="center", transform=ax_heat.transAxes)
        ax_heat.set_axis_off()

    # Panel (c): Causal RC-PLE layer-knockout loss delta (motif vs background sites)
    if ax_ko is not None and ko_layers:
        ko_ids = [int(r["layer"]) for r in ko_layers if "layer" in r]
        d_all = [float(r.get("delta_loss", 0.0)) for r in ko_layers if "layer" in r]
        d_mot = [r.get("motif_site_delta_loss") for r in ko_layers if "layer" in r]
        d_bg = [r.get("bg_site_delta_loss") for r in ko_layers if "layer" in r]
        if any(v is not None for v in d_mot) and any(v is not None for v in d_bg):
            ax_ko.plot(ko_ids, [float(v or 0.0) for v in d_mot], marker="o", color="#D55E00", lw=1.9, label="Motif Sites")
            ax_ko.plot(ko_ids, [float(v or 0.0) for v in d_bg], marker="s", color="#56B4E9", lw=1.7, ls="--", label="Background Sites")
        else:
            ax_ko.plot(ko_ids, d_all, marker="o", color="#0072B2", lw=1.9, label="All Masked Sites")
        ax_ko.axhline(0.0, color="#64748B", lw=0.8, ls=":")
        ax_ko.set_title("(c) Causal Layer-Knockout $\\Delta$MLM Loss")
        ax_ko.set_xlabel("Knocked-Out Layer Index $\\ell$")
        ax_ko.set_ylabel("$\\Delta$ Loss (Knockout $-$ Intact)")
        ax_ko.legend(frameon=False, loc="best")

    saved: list[Path] = []
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        p = figures_dir / f"fig5_rc_ple_motifs.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Figure 6: Supervised Long-Range VEP Probe Scaling (1k -> 32k bp + Dist-TSS)
# =============================================================================


def make_fig6(logs_dir: Path, figures_dir: Path, formats: list[str]) -> list[Path]:
    if not HAS_MATPLOTLIB:
        print("[make_figures] Fig 6 skipped (matplotlib not installed).")
        return []
    probe_files = sorted(logs_dir.glob("eval_*_vep_probe.json"))
    if not probe_files:
        print("[make_figures] Fig 6 skipped (no experiments/logs/eval_*_vep_probe.json yet).")
        return []

    _configure_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6))
    eqtl_task = "variant_effect_causal_eqtl"
    clinvar_task = "variant_effect_pathogenic_clinvar"

    plotted = 0
    tss_bars: list[tuple[str, dict[str, float]]] = []
    for p in probe_files:
        d = _read_json(p)
        if not d:
            continue
        label = d.get("name") or p.stem.replace("eval_", "").replace("_vep_probe", "")
        eq_map = _extract_vep_probe_task(d, eqtl_task)
        cv_map = _extract_vep_probe_task(d, clinvar_task)
        xs_eq = [L for L in VEP_LENGTHS if L in eq_map and not eq_map[L].get("oom") and eq_map[L].get("auroc") is not None]
        xs_cv = [L for L in VEP_LENGTHS if L in cv_map and not cv_map[L].get("oom") and cv_map[L].get("auroc") is not None]
        if xs_eq:
            axes[0].plot(xs_eq, [float(eq_map[L]["auroc"]) for L in xs_eq], marker="o", lw=1.8, label=label)
            plotted += 1
            max_L = max(xs_eq)
            t_bins = eq_map[max_L].get("tss_bin_summary") or {}
            if t_bins:
                tss_bars.append((f"{label} ({max_L // 1024}k)", {k: float(v["auroc_mean"]) for k, v in t_bins.items() if v.get("auroc_mean") is not None}))
        if xs_cv:
            axes[1].plot(xs_cv, [float(cv_map[L]["auroc"]) for L in xs_cv], marker="s", lw=1.8, label=label)
            plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("[make_figures] Fig 6 skipped (eval_*_vep_probe.json contain no valid AUROC points).")
        return []

    for ax, ttl in ((axes[0], "(a) Supervised Causal eQTL Probe"), (axes[1], "(b) Supervised ClinVar VEP Probe")):
        ax.set_title(ttl)
        ax.set_xscale("log", base=2)
        ax.set_xticks(VEP_LENGTHS)
        ax.set_xticklabels(["1k", "4k", "16k", "32k"])
        ax.set_xlabel("Context Length (bp)")
        ax.set_ylabel("Test AUROC")
        ax.legend(frameon=False, fontsize=7.5)

    axes[2].set_title("(c) eQTL AUROC by Distance to TSS")
    if tss_bars:
        bin_order = [b for b in ("<=4k", "4k..16k", ">16k") if any(b in m for _, m in tss_bars)]
        if not bin_order:
            bin_order = sorted({b for _, m in tss_bars for b in m})
        w = 0.8 / max(1, len(tss_bars))
        for idx, (lbl, m) in enumerate(tss_bars):
            xs = [i + (idx - (len(tss_bars) - 1) / 2.0) * w for i in range(len(bin_order))]
            ys = [m.get(b, 0.0) for b in bin_order]
            axes[2].bar(xs, ys, width=w, label=lbl)
        axes[2].set_xticks(range(len(bin_order)))
        axes[2].set_xticklabels(bin_order)
        axes[2].set_ylabel("Test AUROC")
        axes[2].legend(frameon=False, fontsize=7.0)
    else:
        axes[2].text(0.5, 0.5, "No TSS bin breakdown", ha="center", va="center", transform=axes[2].transAxes)

    saved: list[Path] = []
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        p = figures_dir / f"fig6_vep_probe_scaling.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Auto-Generated LaTeX Table Macros (paper/generated_tables.tex)
# =============================================================================


def _find_first_json(logs_dir: Path, names: list[str]) -> dict[str, Any] | None:
    for name in names:
        d = _read_json(logs_dir / name)
        if d:
            return d
    return None


def _macro_cmd(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def _format_compare_stats(cmp_log: dict[str, Any] | None, default: str = r"\tbd{Phase 4}") -> tuple[str, str]:
    """Return (bootstrap_ci_str, wilcoxon_p_str) from eval_downstream.py --compare-json output."""
    if not cmp_log:
        return default, default
    pb = cmp_log.get("paired_bootstrap") or {}
    wilc = cmp_log.get("wilcoxon_signed_rank") or {}
    if pb.get("mean_diff") is not None and pb.get("ci95_low") is not None and pb.get("ci95_high") is not None:
        ci_str = f"{float(pb['mean_diff']):+.3f} [{float(pb['ci95_low']):+.3f}, {float(pb['ci95_high']):+.3f}]"
    else:
        ci_str = default
    p_val = wilc.get("p_two_sided")
    p_str = _fmt_sci(p_val, default)
    return ci_str, p_str


def generate_latex_tables(logs_dir: Path, out_path: Path) -> Path:
    """Scan experiments/logs/*.json and emit paper/generated_tables.tex.

    Never fabricates any number: missing logs emit `\\tbd{Phase X}`.
    """
    lines: list[str] = [
        "% AUTO-GENERATED by scripts/make_figures.py from experiments/logs/*.json",
        "% DO NOT EDIT MANUALLY — re-run `python3 scripts/make_figures.py --tables`.",
        "% Scientific integrity rule: every numeric value comes strictly from real JSON logs;",
        "% pending runs are explicitly marked via \\tbd{Phase X}.",
        "",
    ]

    var_macro_suffix = {
        "transformer": "Bone",
        "bi_ssm": "Btwo",
        "pure_deltanet": "Bthree",
        "hybrid_no_ple": "Bfour",
        "deltakmer_input_only": "InputPle",
        "deltakmer": "Deltakmer",
    }

    eff_raw = _read_json(logs_dir / "bench_efficiency_gc.json") or _read_json(logs_dir / "bench_efficiency.json")
    eff_parsed = _parse_efficiency_log(eff_raw) if eff_raw else {}

    ablation_log_names: dict[str, list[str]] = {
        "transformer": ["train_ablation_b1_transformer.json", "train_ablation_transformer.json"],
        "bi_ssm": ["train_ablation_b2_bi_ssm.json", "train_ablation_bi_ssm.json"],
        "pure_deltanet": ["train_ablation_b3_pure_deltanet.json", "train_ablation_pure_deltanet.json"],
        "hybrid_no_ple": ["train_ablation_b4_hybrid_no_ple.json", "train_ablation_hybrid_no_ple.json"],
        "deltakmer_input_only": ["train_ablation_b4plus_input_ple.json", "train_ablation_deltakmer_input_only.json"],
        "deltakmer": ["train_ablation_deltakmer.json"],
    }
    ablation_eval_names: dict[str, list[str]] = {
        "transformer": [
            "eval_ablation_b1_transformer_nt18.json",
            "eval_ablation_b1_transformer.json",
            "eval_b1_transformer_nt18.json",
            "eval_transformer.json",
            "eval_nt18_transformer.json",
        ],
        "bi_ssm": [
            "eval_ablation_b2_bi_ssm_nt18.json",
            "eval_ablation_b2_bi_ssm.json",
            "eval_b2_bi_ssm_nt18.json",
            "eval_bi_ssm.json",
            "eval_nt18_bi_ssm.json",
        ],
        "pure_deltanet": [
            "eval_ablation_b3_pure_deltanet_nt18.json",
            "eval_ablation_b3_pure_deltanet.json",
            "eval_b3_pure_deltanet_nt18.json",
            "eval_pure_deltanet.json",
            "eval_nt18_pure_deltanet.json",
        ],
        "hybrid_no_ple": [
            "eval_ablation_b4_hybrid_no_ple_nt18.json",
            "eval_ablation_b4_hybrid_no_ple.json",
            "eval_b4_hybrid_no_ple_nt18.json",
            "eval_hybrid_no_ple.json",
            "eval_nt18_hybrid_no_ple.json",
        ],
        "deltakmer_input_only": [
            "eval_ablation_b4plus_input_ple_nt18.json",
            "eval_ablation_b4plus_input_ple.json",
            "eval_b4plus_input_ple_nt18.json",
            "eval_deltakmer_input_only.json",
        ],
        "deltakmer": [
            "eval_ablation_deltakmer_nt18.json",
            "eval_ablation_deltakmer.json",
            "eval_deltakmer.json",
            "eval_nt18_deltakmer.json",
        ],
    }

    ablation_chr22_names: dict[str, list[str]] = {
        "transformer": ["eval_ablation_b1_transformer_chr22.json"],
        "bi_ssm": ["eval_ablation_b2_bi_ssm_chr22.json"],
        "pure_deltanet": ["eval_ablation_b3_pure_deltanet_chr22.json"],
        "hybrid_no_ple": ["eval_ablation_b4_hybrid_no_ple_chr22.json"],
        "deltakmer_input_only": ["eval_ablation_b4plus_input_ple_chr22.json"],
        "deltakmer": ["eval_ablation_deltakmer_chr22.json"],
    }

    cal_log = _read_json(logs_dir / "train_phase2_calibration.json") or {}
    cal_probes = cal_log.get("probes") or {}
    cal_probe_names: dict[str, str] = {
        "transformer": "ablation_b1_transformer",
        "bi_ssm": "ablation_b2_bi_ssm",
        "pure_deltanet": "ablation_b3_pure_deltanet",
        "hybrid_no_ple": "ablation_b4_hybrid_no_ple",
        "deltakmer_input_only": "ablation_b4plus_input_ple",
        "deltakmer": "ablation_deltakmer",
    }

    # --- Table 1: Controlled Iso-Active Ablation (Phase 2) ---
    lines.append("% --- Table 1: Controlled Iso-Active Architecture Ablation (Phase 2) ---")
    for var in ABLATION_ORDER:
        sfx = var_macro_suffix[var]
        tlog = _find_first_json(logs_dir, ablation_log_names[var])
        eval_log = _find_first_json(logs_dir, ablation_eval_names[var])
        chr_log = _find_first_json(logs_dir, ablation_chr22_names[var])
        chr_suite = _extract_suite_metrics(chr_log, "mlm_test")
        gb_log = _find_first_json(logs_dir, [f"eval_gb8_{var}.json"] + ablation_eval_names[var])
        pcounts = (tlog or {}).get("param_counts") or {}
        is_ple_variant = var in ("deltakmer", "deltakmer_input_only")

        active_p = _fmt_params_m(pcounts.get("active_backbone"), r"\tbd{Phase 2}")
        ple_p = "0" if not is_ple_variant else _fmt_params_m(pcounts.get("rc_ple"), r"\tbd{Phase 2}")
        tokens_b = _fmt_tokens_b(_extract_tokens_seen(tlog), r"\tbd{Phase 2}")
        val_ppl = _fmt_float(_extract_last_val_ppl(tlog), 4, r"\tbd{Phase 2}")
        chr_ppl = _fmt_float(chr_suite.get("perplexity"), 4, r"\tbd{Phase 4}")
        nt_mcc = _fmt_float(_extract_classification_avg(eval_log, "nt18", "mcc"), 3, r"\tbd{Phase 2/4}")
        gb_acc = _fmt_float(_extract_classification_avg(gb_log, "gb8", "accuracy"), 3, r"\tbd{Phase 4}")

        # Standardized iso-hardware L4 throughput (4096 bp, identical bs=8 x ga=8, grad_ckpt=True)
        # from train_phase2_calibration.json, with training-run fallback if calibration absent.
        cprobe = cal_probes.get(cal_probe_names[var]) or {}
        std_thr_val = cprobe.get("steady_kbp_per_sec")
        if std_thr_val is None:
            std_thr_val = _extract_throughput_kbp(tlog)
        thr_str = _fmt_float(std_thr_val, 2, r"\tbd{Phase 2}")

        lines.append(_macro_cmd(f"tabOneActive{sfx}", active_p))
        lines.append(_macro_cmd(f"tabOnePle{sfx}", ple_p))
        lines.append(_macro_cmd(f"tabOneTokens{sfx}", tokens_b))
        lines.append(_macro_cmd(f"tabOneValPpl{sfx}", val_ppl))
        lines.append(_macro_cmd(f"tabOneChrPpl{sfx}", chr_ppl))
        lines.append(_macro_cmd(f"tabOneNtMcc{sfx}", nt_mcc))
        lines.append(_macro_cmd(f"tabOneGbAcc{sfx}", gb_acc))
        lines.append(_macro_cmd(f"tabOneThr{sfx}", thr_str))

        if var in ("transformer", "bi_ssm", "pure_deltanet", "hybrid_no_ple", "deltakmer"):
            acats = _extract_nt18_category_means(eval_log)
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}Histone", _fmt_float(acats.get("histone"), 3, r"\tbd{Phase 4}")))
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}Promoter", _fmt_float(acats.get("promoter"), 3, r"\tbd{Phase 4}")))
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}Enhancer", _fmt_float(acats.get("enhancer"), 3, r"\tbd{Phase 4}")))
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}Splice", _fmt_float(acats.get("splice"), 3, r"\tbd{Phase 4}")))
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}RcFlip", _fmt_pct(_extract_classification_avg(eval_log, "nt18", "rc_flip_rate"), 2, True, r"\tbd{Phase 4}")))

    # --- Table 2: NT-18 & GB-8 Downstream Benchmarks + SOTA Baselines + RC-Flip & Significance (Phase 4) ---
    lines.append("")
    lines.append("% --- Table 2: Downstream Regulatory Genomics, RC-Flip & Significance (Phase 4) ---")
    sota_specs = [
        ("Ntvtwo", "eval_sota_ntv2_50m_nt18.json", "eval_sota_ntv2_50m_vep.json"),
        ("Dnaberttwo", "eval_sota_dnabert2_117m_nt18.json", "eval_sota_dnabert2_117m_vep.json"),
        ("Hyenadna", "eval_sota_hyenadna_32k_nt18.json", "eval_sota_hyenadna_32k_vep.json"),
        ("Caduceus", "eval_sota_caduceus_ps_131k_nt18.json", "eval_sota_caduceus_ps_131k_vep.json"),
    ]
    for stag, nt_fn, _ in sota_specs:
        slog = _read_json(logs_dir / nt_fn)
        scats = _extract_nt18_category_means(slog)
        lines.append(_macro_cmd(f"tabTwoSota{stag}Histone", _fmt_float(scats.get("histone"), 3, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}Promoter", _fmt_float(scats.get("promoter"), 3, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}Enhancer", _fmt_float(scats.get("enhancer"), 3, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}Splice", _fmt_float(scats.get("splice"), 3, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}Avg", _fmt_float(_extract_classification_avg(slog, "nt18", "mcc"), 3, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}RcFlip", _fmt_pct(_extract_classification_avg(slog, "nt18", "rc_flip_rate"), 2, True, r"\tbd{Phase 4}")))

    nt_main = _find_first_json(
        logs_dir,
        ["eval_60m_nt18_lp.json", "eval_60m_nt18.json", "eval_deltakmer_60m.json", "eval_nt18_deltakmer_60m.json", "eval_nt18_deltakmer.json"],
    )
    gb_main = _find_first_json(
        logs_dir,
        ["eval_60m_gb8_lp.json", "eval_60m_gb8.json", "eval_deltakmer_60m.json", "eval_gb8_deltakmer_60m.json", "eval_gb8_deltakmer.json"],
    )
    cmp_nt = _find_first_json(logs_dir, ["compare_nt18_deltakmer_vs_best.json", "compare_nt18.json"])
    cmp_gb = _find_first_json(logs_dir, ["compare_gb8_deltakmer_vs_best.json", "compare_gb8.json"])

    nt_cats = _extract_nt18_category_means(nt_main)
    nt_ci, nt_wilc = _format_compare_stats(cmp_nt)
    gb_ci, gb_wilc = _format_compare_stats(cmp_gb)

    lines.append(_macro_cmd("tabTwoNtHistone", _fmt_float(nt_cats.get("histone"), 3, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabTwoNtPromoter", _fmt_float(nt_cats.get("promoter"), 3, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabTwoNtEnhancer", _fmt_float(nt_cats.get("enhancer"), 3, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabTwoNtSplice", _fmt_float(nt_cats.get("splice"), 3, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabTwoNtAvg", _fmt_float(_extract_classification_avg(nt_main, "nt18", "mcc"), 3, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabTwoNtRcFlip", _fmt_pct(_extract_classification_avg(nt_main, "nt18", "rc_flip_rate"), 2, True, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabTwoGbAcc", _fmt_float(_extract_classification_avg(gb_main, "gb8", "accuracy"), 3, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabTwoGbFone", _fmt_float(_extract_classification_avg(gb_main, "gb8", "macro_f1"), 3, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabTwoGbRcFlip", _fmt_pct(_extract_classification_avg(gb_main, "gb8", "rc_flip_rate"), 2, True, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabTwoNtBootCi", nt_ci))
    lines.append(_macro_cmd("tabTwoNtWilcoxonP", nt_wilc))
    lines.append(_macro_cmd("tabTwoGbBootCi", gb_ci))
    lines.append(_macro_cmd("tabTwoGbWilcoxonP", gb_wilc))

    # --- Table 3: Long-Range VEP + Empirical RC-LLR Diff (Phase 4) ---
    lines.append("")
    lines.append("% --- Table 3: Long-Range Variant Effect Prediction (Zero-Shot LLR AUROC, Phase 4) ---")
    len_tag = {
        1024: "OneK",
        4096: "FourK",
        16384: "SixteenK",
        32768: "ThirtyTwoK",
        65536: "SixtyFourK",
        131072: "OneThirtyOneK",
    }
    for stag, _, vep_fn in sota_specs:
        vep_log = _read_json(logs_dir / vep_fn)
        by_len = _extract_vep_by_length(vep_log)
        for slen in VEP_LENGTHS:
            rec = by_len.get(slen)
            if rec is None:
                val_str = r"\tbd{Phase 4}"
            elif rec.get("exceeds_max_len"):
                val_str = r"\textsc{MaxLen}"
            elif rec.get("oom"):
                val_str = r"\textsc{OOM}"
            else:
                val_str = _fmt_float(rec.get("auroc"), 3, r"\tbd{Phase 4}")
                if rec.get("partial_oom") or rec.get("partial_max_len"):
                    val_str = f"{val_str}$^\\dagger$"
            lines.append(_macro_cmd(f"tabThreeVepSota{stag}{len_tag[slen]}", val_str))
        lines.append(_macro_cmd(f"tabThreeVepRcDiffSota{stag}", _fmt_float(_extract_vep_max_rc_diff(vep_log), 3, r"\tbd{Phase 4}")))

    for var in VARIANT_ORDER:
        sfx = var_macro_suffix[var]
        vep_candidates = [f"eval_vep_{var}.json", f"eval_{var}.json"]
        if var == "deltakmer":
            vep_candidates = ["eval_60m_vep.json", "eval_vep_deltakmer_60m.json", "eval_deltakmer_60m.json"] + vep_candidates
        vep_log = _find_first_json(logs_dir, vep_candidates)
        by_len = _extract_vep_by_length(vep_log)
        for slen in VEP_LENGTHS:
            rec = by_len.get(slen)
            if rec is None:
                val_str = r"\tbd{Phase 4}"
            elif rec.get("exceeds_max_len"):
                val_str = r"\textsc{MaxLen}"
            elif rec.get("oom"):
                val_str = r"\textsc{OOM}"
            else:
                val_str = _fmt_float(rec.get("auroc"), 3, r"\tbd{Phase 4}")
            lines.append(_macro_cmd(f"tabThreeVep{sfx}{len_tag[slen]}", val_str))
        rc_diff = _extract_vep_max_rc_diff(vep_log)
        rc_str = "$0.0$" if rc_diff == 0.0 else _fmt_sci(rc_diff, r"\tbd{Phase 4}")
        lines.append(_macro_cmd(f"tabThreeVepRcDiff{sfx}", rc_str))

    # --- Table 3b: Supervised Long-Context VEP Linear Probe (eval_*_vep_probe.json) ---
    lines.append("")
    lines.append("% --- Table 3b: Supervised Long-Range VEP Linear Probe (Phase 4) ---")
    probe_specs = [
        ("Ntvtwo", ["eval_sota_ntv2_50m_vep_probe.json", "eval_ntv2_50m_vep_probe.json"]),
        ("Dnaberttwo", ["eval_sota_dnabert2_117m_vep_probe.json", "eval_dnabert2_117m_vep_probe.json"]),
        ("Hyenadna", ["eval_sota_hyenadna_32k_vep_probe.json", "eval_hyenadna_32k_vep_probe.json"]),
        ("Caduceus", ["eval_sota_caduceus_ps_131k_vep_probe.json", "eval_caduceus_ps_131k_vep_probe.json"]),
        ("SixtyM", ["eval_60m_vep_probe.json", "eval_deltakmer_60m_vep_probe.json"]),
    ]
    for ptag, fns in probe_specs:
        plog = _find_first_json(logs_dir, fns)
        eq_map = _extract_vep_probe_task(plog, "variant_effect_causal_eqtl")
        rc_flips: list[float] = []
        for slen in VEP_LENGTHS:
            rec = eq_map.get(slen)
            if rec is None:
                val_str = r"\tbd{Phase 4}"
            elif rec.get("exceeds_max_len"):
                val_str = r"\textsc{MaxLen}"
            elif rec.get("oom"):
                val_str = r"\textsc{OOM}"
            else:
                val_str = _fmt_float(rec.get("auroc"), 3, r"\tbd{Phase 4}")
                if rec.get("rc_flip_rate") is not None:
                    rc_flips.append(float(rec["rc_flip_rate"]))
            lines.append(_macro_cmd(f"tabVepProbeEqtl{ptag}{len_tag[slen]}", val_str))
        max_flip = max(rc_flips) if rc_flips else None
        lines.append(_macro_cmd(f"tabVepProbeRcFlip{ptag}", _fmt_pct(max_flip, 2, True, r"\tbd{Phase 4}")))

    # --- Table 4: Systems Efficiency Scaling (1k-131k bp, L4 BF16 grad-checkpoint, Phase 4) ---
    lines.append("")
    lines.append("% --- Table 4: Systems Efficiency Scaling (1k-131k bp, NVIDIA L4, Phase 4) ---")
    for var in VARIANT_ORDER:
        sfx = var_macro_suffix[var]
        vmap = eff_parsed.get(var, {})
        for slen in EFFICIENCY_LENGTHS:
            rec = vmap.get(slen)
            if rec is None:
                cell = r"\tbd{Phase 4}"
            elif rec.get("oom"):
                cell = r"\textsc{OOM}"
            else:
                kbp = _get_eff_kbp(rec)
                vram = rec.get("peak_vram_gb") or rec.get("peak_memory_gb")
                cell = f"{kbp:.2f} / {float(vram):.2f}" if (kbp is not None and vram is not None) else r"\tbd{Phase 4}"
            lines.append(_macro_cmd(f"tabFourEff{sfx}{len_tag[slen]}", cell))

    # --- Table 5: RC-PLE Biological Motif Enrichment (Phase 4) ---
    lines.append("")
    lines.append("% --- Table 5: RC-PLE Motif Enrichment across Network Depth (Phase 4) ---")
    motif_log = _find_first_json(logs_dir, ["motif_60m_chr22.json", "motif_ple.json", "motif_deltakmer_60m.json"]) or {}
    stage_summary = motif_log.get("stage_summary") or {}
    fam_labels = {
        "cpg_3mer": "CpG 3-mer",
        "start_codon": "Start codon",
        "stop_codon": "Stop codon",
        "tata_at_3mer": "TATA AT 3-mer",
        "splice_3mer": "Splice 3-mer",
        "tata_box": "TATA box",
        "caat_box": "CAAT box",
        "gc_box": "GC box",
        "splice_donor": r"$5'$ splice donor",
        "splice_acceptor": r"$3'$ splice acceptor",
        "kozak": "Kozak",
        "polya_signal": "PolyA signal",
        "ctcf_core": "CTCF core",
        "cpg_island": "CpG island",
    }

    for band_cap, band_key in (("Early", "early"), ("Middle", "middle"), ("Late", "late")):
        srec = stage_summary.get(band_key)
        if not isinstance(srec, dict):
            lines.append(_macro_cmd(f"tabFiveGate{band_cap}", r"\tbd{Phase 4}"))
            lines.append(_macro_cmd(f"tabFiveTopKmers{band_cap}", r"\tbd{Phase 4}"))
            lines.append(_macro_cmd(f"tabFiveMotifs{band_cap}", r"\tbd{Phase 4}"))
            lines.append(_macro_cmd(f"tabFivePval{band_cap}", r"\tbd{Phase 4}"))
            continue

        gate_str = _fmt_float(srec.get("gate_mean_abs_avg"), 4, r"\tbd{Phase 4}")
        kmers_map = srec.get("kmers") or {}

        sig_fams: list[tuple[float, float, str, str, dict[str, Any]]] = []
        for kscale in ("3mer", "6mer"):
            enr_map = ((kmers_map.get(kscale) or {}).get("motif_enrichment") or {})
            for fam, frec in enr_map.items():
                if fam == "all_biological_motifs" or not isinstance(frec, dict):
                    continue
                fdr_q = frec.get("perm_fdr_q")
                mw_p = frec.get("mann_whitney_p")
                mean_z = float(frec.get("mean_zscore") or 0.0)
                fold = float(frec.get("fold_enrichment") or 0.0)
                is_sig = (fdr_q is not None and float(fdr_q) < 0.05) or (mw_p is not None and float(mw_p) < 0.05)
                if is_sig and (mean_z > 0.0 or fold > 1.0):
                    q_sort = float(fdr_q) if fdr_q is not None else 1.0
                    p_sort = float(mw_p) if mw_p is not None else 1.0
                    sig_fams.append((q_sort, p_sort, kscale, fam, frec))
        sig_fams.sort(key=lambda t: (t[0], t[1]))

        primary_kscale = sig_fams[0][2] if sig_fams else "6mer"
        top_list = (kmers_map.get(primary_kscale) or {}).get("top_canonical_kmers") or []
        top_pairs: list[str] = []
        for it in top_list[:3]:
            ck = it.get("canonical_kmer")
            rc = it.get("rc_kmer")
            if ck and rc:
                top_pairs.append(f"\\texttt{{{_latex_escape(ck)}/{_latex_escape(rc)}}}")
            elif ck:
                top_pairs.append(f"\\texttt{{{_latex_escape(ck)}}}")
        kmer_str = (f"{primary_kscale[0]}-mer: " + ", ".join(top_pairs)) if top_pairs else r"\tbd{Phase 4}"

        if sig_fams:
            motif_parts: list[str] = []
            for _, _, _, fam, frec in sig_fams[:3]:
                lbl = fam_labels.get(fam, _latex_escape(fam))
                fold = frec.get("fold_enrichment")
                if fold is not None and float(fold) > 1.0:
                    motif_parts.append(f"{lbl} ({float(fold):.2f}$\\times$)")
                else:
                    motif_parts.append(lbl)
            motif_str = ", ".join(motif_parts)
            top_frec = sig_fams[0][4]
            mw_p = top_frec.get("mann_whitney_p")
            fdr_q = top_frec.get("perm_fdr_q")
            if mw_p is not None and fdr_q is not None:
                pval_str = f"{float(mw_p):.5f} ($q={float(fdr_q):.4f}$)"
            elif mw_p is not None:
                pval_str = _fmt_sci(mw_p, r"\tbd{Phase 4}")
            else:
                pval_str = r"\tbd{Phase 4}"
        else:
            k6 = kmers_map.get("6mer") or {}
            enr_all = (k6.get("motif_enrichment") or {}).get("all_biological_motifs") or {}
            motif_str = "---"
            pval_str = _fmt_sci(enr_all.get("hypergeom_p") or enr_all.get("mann_whitney_p"), r"\tbd{Phase 4}")

        lines.append(_macro_cmd(f"tabFiveGate{band_cap}", gate_str))
        lines.append(_macro_cmd(f"tabFiveTopKmers{band_cap}", kmer_str))
        lines.append(_macro_cmd(f"tabFiveMotifs{band_cap}", motif_str))
        lines.append(_macro_cmd(f"tabFivePval{band_cap}", pval_str))

    # --- Table 6: Causal RC-PLE Layer-Knockout & Motif-Site Attribution (Phase 4) ---
    lines.append("")
    lines.append("% --- Table 6: Causal RC-PLE Knockout & Motif-Site Attribution (Phase 4) ---")
    ko = motif_log.get("causal_knockout") or {}
    intact = ko.get("intact") or {}
    lines.append(_macro_cmd("tabSixIntactLoss", _fmt_float(intact.get("loss"), 6, r"\tbd{Phase 4}")))
    lines.append(_macro_cmd("tabSixIntactPpl", _fmt_float(intact.get("ppl"), 5, r"\tbd{Phase 4}")))

    ko_stages = ko.get("knockout_stages") or {}
    ko_rows: list[tuple[str, dict[str, Any] | None]] = [
        ("AllPle", ko.get("knockout_all_ple")),
        ("ThreeMer", ko.get("knockout_3mer_only")),
        ("SixMer", ko.get("knockout_6mer_only")),
        ("Early", ko_stages.get("early")),
        ("Middle", ko_stages.get("middle")),
        ("Late", ko_stages.get("late")),
    ]
    for tag, rec in ko_rows:
        r = rec if isinstance(rec, dict) else {}
        lines.append(_macro_cmd(f"tabSixDeltaLoss{tag}", _fmt_signed(r.get("delta_loss"), 6, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"tabSixRelPpl{tag}", _fmt_pct(r.get("rel_ppl_increase_pct"), 4, False, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"tabSixMotifDelta{tag}", _fmt_signed(r.get("motif_site_delta_loss"), 6, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"tabSixBgDelta{tag}", _fmt_signed(r.get("bg_site_delta_loss"), 6, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"tabSixExcessDelta{tag}", _fmt_signed(r.get("motif_vs_bg_excess_delta"), 6, r"\tbd{Phase 4}")))

    # --- Held-Out chr22 Test MLM & Splice Pos-Ctrl Diagnostic (60M Phase 4) ---
    lines.append("")
    lines.append("% --- Held-Out chr22 Test MLM & Positive-Control Diagnostic (60M Phase 4) ---")
    chr_specs = [
        ("FourK", "eval_60m_chr22_mlm.json"),
        ("SixteenK", "eval_60m_chr22_mlm_16k.json"),
        ("ThirtyTwoK", "eval_60m_chr22_mlm_32k.json"),
    ]
    for ltag, fn in chr_specs:
        mlm_suite = _extract_suite_metrics(_read_json(logs_dir / fn), "mlm_test")
        lines.append(_macro_cmd(f"chrTestMlmPpl{ltag}", _fmt_float(mlm_suite.get("perplexity"), 4, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"chrTestMlmAcc{ltag}", _fmt_pct(mlm_suite.get("masked_accuracy"), 2, True, r"\tbd{Phase 4}")))
        lines.append(_macro_cmd(f"chrTestMlmRc{ltag}", _fmt_sci(mlm_suite.get("rc_prob_max_abs_diff"), r"\tbd{Phase 4}")))

    for ptag, pfn in (
        ("SixtyM", "eval_60m_pos_ctrl.json"),
        ("Ntvtwo", "eval_vep_pos_ctrl_ntv2_50m.json"),
        ("Caduceus", "eval_vep_pos_ctrl_caduceus_ps_131k.json"),
    ):
        pos_ctrl_log = _read_json(logs_dir / pfn)
        pos_by_len = _extract_vep_by_length(pos_ctrl_log)
        pos_rec = pos_by_len.get(512) or {}
        lines.append(_macro_cmd(f"vepPosCtrlAuroc{ptag}", _fmt_float(pos_rec.get("auroc"), 4, r"\tbd{Phase 4}")))
        pos_rc = pos_rec.get("rc_llr_max_abs_diff")
        lines.append(
            _macro_cmd(
                f"vepPosCtrlRcDiff{ptag}",
                "$0.0$" if pos_rc == 0.0 else _fmt_float(pos_rc, 3, r"\tbd{Phase 4}"),
            )
        )

    # --- Phase 0 CUDA Verification Macros (from phase0_smoke.json & train_phase0_smoke_5m.json) ---
    lines.append("")
    lines.append("% --- Phase 0 CUDA RC-Exactness & Smoke Verification ---")
    p0_log = _read_json(logs_dir / "phase0_smoke.json") or {}
    p0_rc = ((p0_log.get("steps") or {}).get("rc_exactness_cuda") or {})
    if p0_rc:
        equiv_max = max(float(v["rc_equivariance_max_diff"]) for v in p0_rc.values() if "rc_equivariance_max_diff" in v)
        inv_max = max(float(v["rc_invariance_max_diff"]) for v in p0_rc.values() if "rc_invariance_max_diff" in v)
        lines.append(_macro_cmd("phaseZeroRcEquivMax", "$0.0$" if equiv_max == 0.0 else _fmt_sci(equiv_max)))
        lines.append(_macro_cmd("phaseZeroRcInvMax", _fmt_sci(inv_max)))
    else:
        lines.append(_macro_cmd("phaseZeroRcEquivMax", r"\tbd{Phase 0}"))
        lines.append(_macro_cmd("phaseZeroRcInvMax", r"\tbd{Phase 0}"))

    p0_train = _read_json(logs_dir / "train_phase0_smoke_5m.json") or ((p0_log.get("steps") or {}).get("smoke_train_200") or {})
    p0_sum = p0_train.get("summary") or {}
    lines.append(_macro_cmd("phaseZeroSmokeValLoss", _fmt_float(p0_sum.get("best_val_loss"), 5, r"\tbd{Phase 0}")))
    lines.append(_macro_cmd("phaseZeroSmokeValPpl", _fmt_float(p0_sum.get("best_val_ppl"), 4, r"\tbd{Phase 0}")))

    # --- Phase 3 Main 60M & Abstract Highlights ---
    lines.append("")
    lines.append("% --- Abstract & Phase 3 Main Model Highlights ---")
    main_log = _find_first_json(
        logs_dir,
        ["train_deltakmer_60m_stage3.json", "train_deltakmer_60m_main.json", "train_deltakmer_60m.json"],
    )
    lines.append(_macro_cmd("absValPplMain", _fmt_float(_extract_last_val_ppl(main_log), 3, r"\tbd{Phase 3}")))
    lines.append(_macro_cmd("absNtAvgMain", r"\tabTwoNtAvg"))
    lines.append(_macro_cmd("absGbAccMain", r"\tabTwoGbAcc"))
    lines.append(_macro_cmd("absVepLongMain", r"\tabThreeVepDeltakmerThirtyTwoK"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate DeltaKmer publication figures and LaTeX table macros from verified JSON logs."
    )
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR, help="Directory containing JSON logs")
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR, help="Output directory for figures")
    parser.add_argument("--tables-out", type=Path, default=DEFAULT_TABLES_OUT, help="Output LaTeX macros file")
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["pdf", "png", "svg"],
        help="Output formats when matplotlib is available (default: pdf png svg)",
    )
    parser.add_argument(
        "--tables",
        action="store_true",
        help="Shortcut for `--only tables` (auto-generate paper/generated_tables.tex only)",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        choices=["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "tables"],
        default=None,
        help="Optionally generate only selected artifacts",
    )
    args = parser.parse_args()

    if args.tables:
        targets = {"tables"}
    else:
        targets = set(args.only) if args.only else {"fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "tables"}

    print(f"[make_figures] matplotlib={HAS_MATPLOTLIB} numpy={HAS_NUMPY} logs_dir={args.logs_dir}")

    generated: list[Path] = []
    if "fig1" in targets:
        generated.extend(make_fig1(args.figures_dir, args.formats))
    if "fig2" in targets:
        generated.extend(make_fig2(args.logs_dir, args.figures_dir, args.formats))
    if "fig3" in targets:
        generated.extend(make_fig3(args.logs_dir, args.figures_dir, args.formats))
    if "fig4" in targets:
        generated.extend(make_fig4(args.logs_dir, args.figures_dir, args.formats))
    if "fig5" in targets:
        generated.extend(make_fig5(args.logs_dir, args.figures_dir, args.formats))
    if "fig6" in targets:
        generated.extend(make_fig6(args.logs_dir, args.figures_dir, args.formats))
    if "tables" in targets:
        generated.append(generate_latex_tables(args.logs_dir, args.tables_out))

    for p in generated:
        print(f"[make_figures] Wrote {p}")


if __name__ == "__main__":
    main()
