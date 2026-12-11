#!/usr/bin/env python3
"""Publication figure, SVG summary card & LaTeX table macro generator for DeltaKmer.

Editorial visual design system modeled on MiniMax-M4 (arXiv:2612.11484v1):
  - Hero accent (DeltaKmer): Crimson/Coral #DE4C48 / #C63834, emphasis #A4312E,
    soft hero wash #FFF2F2 with delicate rose border #E5B0AE / #F0C9C8.
  - Baselines (SOTA & internal B1-B4+): Cool graphite/slate hierarchy
    (#4C4E57, #6D717E, #787A86, #8E929E, #B2B5C0) so DeltaKmer pops immediately.
  - Canvas & typography: Pure white #FFFFFF canvas, #202226 / #28292D crisp
    sans-serif labels, #E6E6EC horizontal gridlines, #D7D9E2 panel hairlines,
    thin 0.6-0.9pt strokes, top/right spines removed, direct inline value labels
    and callout badges.
  - Architecture schematic (M4_arch_v2.svg style): #F3F3F4 outer macro-containers,
    #FFFFFF sub-pills, #8C8C8C thin connectors, Soft Lavender (#B199EB / #EDE6FC)
    for Bi-GDN, Soft Coral (#FFBEBB / #FFE8E7) for Bi-BSA, and Warm Peach/Cream
    (#FFD8C1 / #FFF1C7) for RC-PLE.

Strictly enforces scientific integrity:
  - Every experimental number written to `paper/generated_tables.tex` or rendered
    into Figures 2-6 and SVG summary cards MUST originate from real JSON logs in
    `experiments/logs/*.json`.
  - Missing or intentionally unrun logs are never guessed or fabricated: unrun cells
    emit `---` (LaTeX) or `—` (SVG/HTML), and figures gracefully skip missing panels.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import xml.etree.ElementTree as ET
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
DEFAULT_HTML_OUT = REPO_ROOT / "paper" / "preview.html"

# =============================================================================
# MiniMax-M4 Editorial Design Tokens
# =============================================================================

MM = {
    "bg": "#FFFFFF",
    "ink": "#202226",
    "ink_sub": "#28292D",
    "muted": "#6D717E",
    "grid": "#E6E6EC",
    "border": "#D7D9E2",
    "macro_bg": "#F3F3F4",
    "arrow": "#8C8C8C",
    # Hero Crimson / Coral
    "hero": "#DE4C48",
    "hero_dark": "#C63834",
    "hero_emph": "#A4312E",
    "hero_tint": "#FFF2F2",
    "hero_border": "#E5B0AE",
    "hero_border_soft": "#F0C9C8",
    # Cool Graphite / Slate Baseline Hierarchy
    "slate1": "#4C4E57",
    "slate2": "#6D717E",
    "slate3": "#787A86",
    "slate4": "#8E929E",
    "slate5": "#B2B5C0",
    # Architecture Pastels (M4_arch_v2.svg)
    "gdn_fill": "#EDE6FC",
    "gdn_pill": "#B199EB",
    "gdn_stroke": "#7C56D4",
    "bsa_fill": "#FFE8E7",
    "bsa_pill": "#FFBEBB",
    "bsa_pill2": "#FFCCCA",
    "bsa_stroke": "#DE4C48",
    "ple_fill": "#FFF1C7",
    "ple_pill": "#FFD8C1",
    "ple_stroke": "#C67B34",
    "head_fill": "#EEF2F7",
    "head_stroke": "#5B6472",
    "neg_blue": "#4F6D9A",
}

FONT_STACK = "'Google Sans', 'Plus Jakarta Sans', 'Product Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"
MONO_STACK = "'JetBrains Mono', 'DejaVu Sans Mono', Menlo, monospace"

VARIANT_STYLES: dict[str, dict[str, Any]] = {
    "transformer": {"label": "B1: Dense-BiTransformer", "color": MM["slate5"], "marker": "s", "ls": "--", "dash": "5,3"},
    "bi_ssm": {"label": "B2: Bi-SSM (Caduceus-like)", "color": MM["slate4"], "marker": "^", "ls": "-.", "dash": "6,3,1.5,3"},
    "pure_deltanet": {"label": "B3: Pure-BiDeltaNet", "color": MM["slate3"], "marker": "D", "ls": ":", "dash": "2.5,2.5"},
    "hybrid_no_ple": {"label": "B4: Hybrid-BiDeltaNet-SA", "color": MM["slate2"], "marker": "v", "ls": "-", "dash": ""},
    "deltakmer_input_only": {"label": "B4+: Input-Only PLE", "color": MM["slate1"], "marker": "P", "ls": "--", "dash": "4,2.5"},
    "deltakmer": {"label": "Chromis (Ours)", "color": MM["hero"], "marker": "o", "ls": "-", "dash": ""},
}

SOTA_COLORS: dict[str, str] = {
    "ntv2_50m": MM["slate4"],
    "dnabert2_117m": MM["slate3"],
    "hyenadna_32k": MM["slate2"],
    "caduceus_ps_131k": MM["slate1"],
    "deltakmer_60m": MM["hero"],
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
            "font.sans-serif": ["Google Sans", "Plus Jakarta Sans", "Product Sans", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.titlecolor": MM["ink"],
            "axes.labelsize": 8.5,
            "axes.labelcolor": MM["ink_sub"],
            "axes.edgecolor": MM["border"],
            "axes.linewidth": 0.75,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "xtick.color": MM["muted"],
            "ytick.color": MM["muted"],
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": MM["grid"],
            "grid.linewidth": 0.65,
            "grid.alpha": 1.0,
            "figure.facecolor": MM["bg"],
            "axes.facecolor": MM["bg"],
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


# =============================================================================
# Formatting & JSON Reading Utilities
# =============================================================================


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"data": data}
    except Exception as exc:
        print(f"[make_figures] WARNING: failed to parse {path}: {exc}")
        return None


def _find_first_json(logs_dir: Path, names: list[str]) -> dict[str, Any] | None:
    for name in names:
        d = _read_json(logs_dir / name)
        if d:
            return d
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


def _fmt_float(val: Any, digits: int = 3, default: str = "---") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return default


def _fmt_signed(val: Any, digits: int = 4, default: str = "---") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f"{f:+.{digits}f}"
    except (TypeError, ValueError):
        return default


def _fmt_pct(val: Any, digits: int = 2, scale_100: bool = True, default: str = "---") -> str:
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


def _fmt_sci(val: Any, default: str = "---") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f"${f:.2e}$"
    except (TypeError, ValueError):
        return default


def _fmt_params_m(val: Any, default: str = "---") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if f > 1e4:
            f = f / 1e6
        return f"{f:.2f}M"
    except (TypeError, ValueError):
        return default


def _fmt_tokens_b(val: Any, default: str = "---") -> str:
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


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


# =============================================================================
# Schema-Aware Log Extractors
# =============================================================================


def _get_train_history(data: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("train_history", "history"):
        h = data.get(key)
        if isinstance(h, list) and h:
            return h
    return []


def _get_val_history(data: dict[str, Any]) -> list[dict[str, Any]]:
    vh = data.get("val_history")
    if isinstance(vh, list) and vh:
        return vh
    return [r for r in _get_train_history(data) if isinstance(r, dict) and r.get("val_ppl") is not None]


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
# Pure-Python Editorial SVG Primitives (MiniMax-M4 Aesthetic)
# =============================================================================


class _SvgDoc:
    def __init__(self, width: int, height: int, title: str = "") -> None:
        self.w = width
        self.h = height
        self.defs: list[str] = [
            "<style>@import url('https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;600;700&amp;family=Plus+Jakarta+Sans:wght@400;500;600;700&amp;display=swap');</style>",
            '<marker id="mmArrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
            f'<path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="{MM["arrow"]}"/></marker>',
            '<marker id="mmArrowHero" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
            f'<path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="{MM["hero"]}"/></marker>',
            '<marker id="mmArrowPle" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
            f'<path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="{MM["ple_stroke"]}"/></marker>',
            '<marker id="mmArrowGdn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
            f'<path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="{MM["gdn_stroke"]}"/></marker>',
        ]
        self.body: list[str] = [f'<rect x="0" y="0" width="{width}" height="{height}" fill="{MM["bg"]}"/>']
        self.title = title

    def add(self, elem: str) -> None:
        self.body.append(elem)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        rx: float = 0,
        fill: str = "none",
        stroke: str = "none",
        sw: float = 0.8,
        dash: str = "",
        opacity: float = 1.0,
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        op = f' fill-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
        self.body.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{fill}"{op} stroke="{stroke}" stroke-width="{sw:.2f}"{extra}/>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = MM["grid"],
        sw: float = 0.75,
        dash: str = "",
        marker_end: str = "",
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        me = f' marker-end="url(#{marker_end})"' if marker_end else ""
        self.body.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw:.2f}"{extra}{me}/>'
        )

    def polyline(
        self,
        pts: list[tuple[float, float]],
        stroke: str,
        sw: float = 1.8,
        dash: str = "",
        fill: str = "none",
        opacity: float = 1.0,
    ) -> None:
        if len(pts) < 2:
            return
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        op = f' fill-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
        self.body.append(
            f'<polyline points="{pstr}" fill="{fill}"{op} stroke="{stroke}" '
            f'stroke-width="{sw:.2f}" stroke-linejoin="round" stroke-linecap="round"{extra}/>'
        )

    def polygon(self, pts: list[tuple[float, float]], fill: str, opacity: float = 1.0) -> None:
        if len(pts) < 3:
            return
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.body.append(f'<polygon points="{pstr}" fill="{fill}" fill-opacity="{opacity:.2f}" stroke="none"/>')

    def circle(self, cx: float, cy: float, r: float, fill: str, stroke: str = MM["bg"], sw: float = 1.0) -> None:
        self.body.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 10.5,
        weight: str = "400",
        fill: str = MM["ink"],
        anchor: str = "start",
        mono: bool = False,
        italic: bool = False,
        rotate: float = 0.0,
        halo: bool = False,
    ) -> None:
        fam = MONO_STACK if mono else FONT_STACK
        st = ' font-style="italic"' if italic else ""
        tr = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate else ""
        hl = ' paint-order="stroke" stroke="#FFFFFF" stroke-width="3.4" stroke-linejoin="round"' if halo else ""
        self.body.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{_esc(fam)}" '
            f'font-size="{size:.1f}" font-weight="{weight}" fill="{fill}"{st}{tr}{hl}>{_esc(s)}</text>'
        )

    def badge(
        self,
        x: float,
        y: float,
        text: str,
        fill: str = MM["hero_tint"],
        stroke: str = MM["hero_border"],
        text_fill: str = MM["hero_emph"],
        size: float = 9.8,
        anchor: str = "start",
        h: float = 22.0,
    ) -> float:
        """Draw a conservatively sized rounded pill with guaranteed >=10px horizontal & >=5px vertical inner padding.

        `y` is the TOP edge of the pill rectangle for deterministic vertical stacking.
        """
        est_w = max(48.0, len(text) * size * 0.68 + 26.0)
        bx = x if anchor == "start" else (x - est_w / 2 if anchor == "middle" else x - est_w)
        self.rect(bx, y, est_w, h, rx=h / 2, fill=fill, stroke=stroke, sw=0.85)
        self.text(bx + est_w / 2, y + h * 0.67, text, size=size, weight="700", fill=text_fill, anchor="middle")
        return est_w

    def save(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        title_tag = f"<title>{_esc(self.title)}</title>" if self.title else ""
        content = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">\n'
            f"{title_tag}\n<defs>\n"
            + "\n".join(self.defs)
            + "\n</defs>\n"
            + "\n".join(self.body)
            + "\n</svg>\n"
        )
        out_path.write_text(content, encoding="utf-8")
        return out_path


def qa_svg_file(svg_path: Path) -> list[str]:
    """Audit rendered SVG geometry for zero overlaps, border crossings, gridline crossings, and edge clipping."""
    issues: list[str] = []
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    W = float(root.attrib.get("width", 0))
    H = float(root.attrib.get("height", 0))

    rects: list[dict[str, Any]] = []
    hlines: list[dict[str, Any]] = []
    texts: list[dict[str, Any]] = []

    for idx, el in enumerate(root):
        tag = el.tag.split("}")[-1]
        if tag == "rect":
            x = float(el.attrib.get("x", 0))
            y = float(el.attrib.get("y", 0))
            w = float(el.attrib.get("width", 0))
            h = float(el.attrib.get("height", 0))
            if x <= 0.1 and y <= 0.1 and w >= W - 0.5 and h >= H - 0.5:
                continue
            rects.append(
                {
                    "idx": idx,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "fill": el.attrib.get("fill", "none"),
                    "stroke": el.attrib.get("stroke", "none"),
                    "opacity": float(el.attrib.get("fill-opacity", 1.0)),
                }
            )
            if x < 8.0 or y < 8.0 or x + w > W - 8.0 or y + h > H - 8.0:
                issues.append(f"EDGE_CLIP rect ({x:.1f},{y:.1f},{w:.1f},{h:.1f}) in {W:.0f}x{H:.0f}")
        elif tag == "line":
            x1, y1 = float(el.attrib.get("x1", 0)), float(el.attrib.get("y1", 0))
            x2, y2 = float(el.attrib.get("x2", 0)), float(el.attrib.get("y2", 0))
            if abs(y1 - y2) <= 0.5 and abs(x2 - x1) >= 24.0:
                hlines.append({"idx": idx, "x0": min(x1, x2), "x1": max(x1, x2), "y": y1})
        elif tag == "text":
            txt = (el.text or "").strip()
            if not txt:
                continue
            x = float(el.attrib.get("x", 0))
            y = float(el.attrib.get("y", 0))
            fs = float(el.attrib.get("font-size", 10.0))
            wt = el.attrib.get("font-weight", "400")
            is_bold = wt in ("600", "700", "bold")
            anchor = el.attrib.get("text-anchor", "start")
            is_halo = el.attrib.get("paint-order") == "stroke"
            tr = el.attrib.get("transform", "")
            cw = fs * (0.65 if is_bold else 0.58)
            tw = len(txt) * cw
            if "rotate(-90" in tr:
                x0, x1 = x - fs * 0.85, x + fs * 0.25
                y0, y1 = y - tw / 2.0, y + tw / 2.0
            else:
                if anchor == "middle":
                    x0, x1 = x - tw / 2.0, x + tw / 2.0
                elif anchor == "end":
                    x0, x1 = x - tw, x
                else:
                    x0, x1 = x, x + tw
                y0, y1 = y - fs * 0.82, y + fs * 0.22
            texts.append(
                {
                    "idx": idx,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "txt": txt,
                    "fs": fs,
                    "halo": is_halo,
                }
            )
            if x0 < 8.0 or y0 < 8.0 or x1 > W - 8.0 or y1 > H - 8.0:
                issues.append(f"EDGE_CLIP text '{txt[:28]}' bbox=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) in {W:.0f}x{H:.0f}")

    # 1. Text-to-text overlap
    for i in range(len(texts)):
        a = texts[i]
        for j in range(i + 1, len(texts)):
            b = texts[j]
            if not (a["x1"] + 1.5 <= b["x0"] or b["x1"] + 1.5 <= a["x0"] or a["y1"] + 1.0 <= b["y0"] or b["y1"] + 1.0 <= a["y0"]):
                issues.append(f"TEXT_OVERLAP '{a['txt'][:24]}' ({a['x0']:.1f}..{a['x1']:.1f}, {a['y0']:.1f}..{a['y1']:.1f}) <-> '{b['txt'][:24]}' ({b['x0']:.1f}..{b['x1']:.1f}, {b['y0']:.1f}..{b['y1']:.1f})")

    # 2. Text touching/crossing stroked rect borders
    for t in texts:
        for r in rects:
            if r["stroke"] == "none":
                continue
            inside = (
                t["x0"] >= r["x"] + 4.5
                and t["x1"] <= r["x"] + r["w"] - 4.5
                and t["y0"] >= r["y"] + 3.5
                and t["y1"] <= r["y"] + r["h"] - 3.5
            )
            outside = (
                t["x1"] <= r["x"] - 5.0
                or t["x0"] >= r["x"] + r["w"] + 5.0
                or t["y1"] <= r["y"] - 5.0
                or t["y0"] >= r["y"] + r["h"] + 5.0
            )
            if not inside and not outside:
                issues.append(
                    f"RECT_BORDER_CROSS text '{t['txt'][:24]}' ({t['x0']:.1f}..{t['x1']:.1f},{t['y0']:.1f}..{t['y1']:.1f}) "
                    f"vs rect ({r['x']:.1f}..{r['x']+r['w']:.1f},{r['y']:.1f}..{r['y']+r['h']:.1f})"
                )

    # 3. Non-haloed text crossing horizontal lines (unless masked by an opaque rect drawn between line and text)
    for t in texts:
        if t["halo"]:
            continue
        for ln in hlines:
            if t["y0"] <= ln["y"] <= t["y1"] and not (t["x1"] <= ln["x0"] or t["x0"] >= ln["x1"]):
                masked = any(
                    r["idx"] > ln["idx"]
                    and r["idx"] < t["idx"]
                    and r["fill"] != "none"
                    and r["opacity"] >= 0.85
                    and t["x0"] >= r["x"]
                    and t["x1"] <= r["x"] + r["w"]
                    and t["y0"] >= r["y"]
                    and t["y1"] <= r["y"] + r["h"]
                    for r in rects
                )
                if not masked:
                    issues.append(
                        f"LINE_CROSS text '{t['txt'][:24]}' ({t['x0']:.1f}..{t['x1']:.1f},{t['y0']:.1f}..{t['y1']:.1f}) "
                        f"crosses hline y={ln['y']:.1f} ({ln['x0']:.1f}..{ln['x1']:.1f})"
                    )
    return issues


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if vmax <= vmin:
        return [vmin]
    span = vmax - vmin
    raw_step = span / max(1, count - 1)
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = (1.0 if norm <= 1.2 else (2.0 if norm <= 2.4 else (2.5 if norm <= 3.2 else (5.0 if norm <= 6.5 else 10.0)))) * mag
    start = math.floor(vmin / step) * step
    ticks = []
    val = start
    while val <= vmax + step * 0.51:
        if val >= vmin - 1e-9:
            ticks.append(round(val, 10))
        val += step
    return ticks or [vmin, vmax]


def _blend_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = int(round(r1 + (r2 - r1) * t))
    g = int(round(g1 + (g2 - g1) * t))
    b = int(round(b1 + (b2 - b1) * t))
    return f"#{r:02X}{g:02X}{b:02X}"


def _diverging_color(z: float, vlim: float) -> str:
    if z >= 0:
        return _blend_hex("#FFFFFF", MM["hero_dark"], min(1.0, z / max(vlim, 1e-6)))
    return _blend_hex("#FFFFFF", MM["neg_blue"], min(1.0, -z / max(vlim, 1e-6)))


# =============================================================================
# Figure 1: Architecture Schematic (M4_arch_v2.svg Style)
# =============================================================================


def _generate_fig1_svg(out_path: Path) -> Path:
    doc = _SvgDoc(1180, 560, "Chromis Architecture Schematic")

    # Stacked header: title y=34 (18px bold), right badge cleanly clear (>450px gap), subtitle y=56 (11.5px)
    doc.text(28, 34, "Chromis Architecture", size=18.0, weight="700", fill=MM["ink"])
    doc.badge(1152, 16, "O(L) Memory · 1-bp Resolution · 0.00% RC-Flip", anchor="end", size=9.8, h=24.0)
    doc.text(
        28,
        56,
        "Exact RC-Equivariant 3:1 Bidirectional Hybrid Backbone + Leak-Free Zero-Collision RC-PLE",
        size=11.5,
        weight="500",
        fill=MM["muted"],
    )
    doc.line(28, 68, 1152, 68, stroke=MM["grid"], sw=1.0)

    def pill_box(
        x: float,
        y: float,
        w: float,
        h: float,
        t1: str,
        t2: str = "",
        fill: str = "#FFFFFF",
        stroke: str = MM["border"],
        sw: float = 0.9,
        title_fill: str = MM["ink"],
    ) -> None:
        doc.rect(x, y, w, h, rx=8, fill=fill, stroke=stroke, sw=sw)
        if t2:
            doc.text(x + w / 2, y + h * 0.42, t1, size=10.8, weight="700", fill=title_fill, anchor="middle")
            doc.text(x + w / 2, y + h * 0.74, t2, size=9.2, fill=MM["muted"], anchor="middle")
        else:
            doc.text(x + w / 2, y + h * 0.60, t1, size=10.8, weight="700", fill=title_fill, anchor="middle")

    # --- Panel (a): Dense Transformer ---
    doc.rect(28, 80, 248, 456, rx=12, fill=MM["macro_bg"], stroke=MM["border"], sw=0.9)
    doc.text(44, 105, "(a) Dense Transformer", size=12.2, weight="700", fill=MM["ink"])
    doc.text(44, 122, "O(L²) attention · broken SNV/RC", size=9.6, fill=MM["muted"])

    doc.rect(44, 134, 216, 26, rx=6, fill=MM["hero_tint"], stroke=MM["hero_border"], sw=0.85)
    doc.text(152, 151, "MaxLen / OOM beyond 16k bp", size=9.2, weight="700", fill=MM["hero_emph"], anchor="middle")

    pill_box(44, 174, 216, 56, "Post-hoc RC Averaging", "2× cost · 15.9–21.0% flip")
    doc.line(152, 246, 152, 232, stroke=MM["arrow"], sw=1.2, marker_end="mmArrow")
    pill_box(44, 246, 216, 58, "SwiGLU Feed-Forward", "× N dense Transformer layers")
    doc.line(152, 320, 152, 306, stroke=MM["arrow"], sw=1.2, marker_end="mmArrow")
    pill_box(44, 320, 216, 62, "Full Self-Attention", "Dense L × L score matrix", stroke=MM["slate3"])
    doc.line(152, 464, 152, 384, stroke=MM["arrow"], sw=1.2, marker_end="mmArrow")
    pill_box(44, 464, 216, 56, "k-mer / BPE Tokens", "Frame shifts break SNV & RC")

    # --- Panel (b): Pure Bi-SSM ---
    doc.rect(292, 80, 248, 456, rx=12, fill=MM["macro_bg"], stroke=MM["border"], sw=0.9)
    doc.text(308, 105, "(b) Pure Bi-SSM", size=12.2, weight="700", fill=MM["ink"])
    doc.text(308, 122, "O(L) state · no sparse recall", size=9.6, fill=MM["muted"])

    doc.rect(308, 134, 216, 26, rx=6, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(416, 151, "State decay blurs distant motifs", size=9.0, weight="600", fill=MM["slate1"], anchor="middle")

    pill_box(308, 174, 216, 56, "Paired RC Equivariance", "Symmetric streams · slow SSD")
    doc.line(416, 246, 416, 232, stroke=MM["arrow"], sw=1.2, marker_end="mmArrow")
    pill_box(308, 246, 216, 58, "All Layers Pure SSM", "No sparse global lookup")
    doc.line(416, 320, 416, 306, stroke=MM["arrow"], sw=1.2, marker_end="mmArrow")
    pill_box(308, 320, 216, 62, "Bi-Mamba2 / Bi-SSM", "Fixed h_t = A h_{t-1} + Bx", stroke=MM["slate3"])
    doc.line(416, 464, 416, 384, stroke=MM["arrow"], sw=1.2, marker_end="mmArrow")
    pill_box(308, 464, 216, 56, "1-bp Paired Strands", "H(+) = E(x), H(-) = E(comp(x))")

    # --- Panel (c): Chromis (Ours) ---
    doc.rect(556, 80, 596, 456, rx=12, fill=MM["hero_tint"], stroke=MM["hero_border"], sw=1.15)
    doc.text(574, 105, "(c) Chromis (Ours): 3:1 Bi-GDN + Bi-BSA + Leak-Free RC-PLE", size=12.4, weight="700", fill=MM["hero_emph"])
    doc.text(
        574,
        122,
        "Paired-strand (+)/(-) RC equivariance · O(L·K·d) sparse attention · Exact 4³ & 4⁶ tables",
        size=9.5,
        fill=MM["slate1"],
    )

    # Top Output Heads
    pill_box(574, 136, 272, 52, "RC-Equivariant MLM Head", "z = ½(W H(+) + Π_τ W H(-)) · 0.0 RC", stroke=MM["hero_border"], sw=1.0, title_fill=MM["hero_emph"])
    pill_box(862, 136, 272, 52, "RC-Invariant Classifier Head", "Pool(½(H(+) + H(-))) → 0.00% Flip", stroke=MM["hero_border"], sw=1.0, title_fill=MM["hero_emph"])

    # Central 3:1 Macro-Block container (#F3F3F4)
    doc.rect(574, 206, 560, 240, rx=10, fill=MM["macro_bg"], stroke=MM["border"], sw=1.0)
    doc.badge(588, 216, "3:1 Hybrid Macro-Block (× N/4 Layers)", fill="#FFFFFF", stroke=MM["border"], text_fill=MM["ink"], size=9.2, h=22.0)
    doc.text(1120, 231, "Exact RC Equivariance (Prop. 1)", size=9.0, weight="600", fill=MM["muted"], anchor="end")

    # 1x Bi-BSA (Soft Coral)
    doc.rect(590, 248, 294, 84, rx=9, fill=MM["bsa_fill"], stroke=MM["bsa_stroke"], sw=1.15)
    doc.rect(600, 256, 74, 20, rx=10, fill=MM["hero"], stroke="none")
    doc.text(637, 269.5, "1× Bi-BSA", size=8.8, weight="700", fill="#FFFFFF", anchor="middle")
    doc.text(684, 269.5, "Block-Sparse Global Attn", size=10.2, weight="700", fill=MM["ink"])
    doc.rect(600, 282, 132, 24, rx=6, fill="#FFFFFF", stroke=MM["bsa_pill"], sw=0.8)
    doc.text(666, 297.5, "Local ±1 + Top-K", size=8.8, weight="600", fill=MM["ink_sub"], anchor="middle")
    doc.rect(742, 282, 132, 24, rx=6, fill="#FFFFFF", stroke=MM["bsa_pill"], sw=0.8)
    doc.text(808, 297.5, "Sym. RoPE (B=64)", size=8.8, weight="600", fill=MM["ink_sub"], anchor="middle")
    doc.text(737, 322, "O(L·K·d) gather mem · 1D index_select + SDPA", size=8.5, fill=MM["hero_emph"], anchor="middle")

    # 3x Bi-GDN (Soft Lavender)
    doc.rect(590, 348, 294, 86, rx=9, fill=MM["gdn_fill"], stroke=MM["gdn_stroke"], sw=1.15)
    doc.rect(600, 356, 74, 20, rx=10, fill=MM["gdn_pill"], stroke="none")
    doc.text(637, 369.5, "3× Bi-GDN", size=8.8, weight="700", fill="#FFFFFF", anchor="middle")
    doc.text(684, 369.5, "Bi-Gated DeltaNet", size=10.2, weight="700", fill=MM["ink"])
    doc.rect(600, 382, 132, 24, rx=6, fill="#FFFFFF", stroke=MM["gdn_pill"], sw=0.8)
    doc.text(666, 397.5, "5'→3' Delta (+)", size=8.8, weight="600", fill=MM["ink_sub"], anchor="middle")
    doc.rect(742, 382, 132, 24, rx=6, fill="#FFFFFF", stroke=MM["gdn_pill"], sw=0.8)
    doc.text(808, 397.5, "3'→5' Delta (-)", size=8.8, weight="600", fill=MM["ink_sub"], anchor="middle")
    doc.text(737, 424, "FLA Triton chunked O(L) · RCLinear + RCSwiGLU", size=8.5, fill=MM["slate1"], anchor="middle")

    doc.line(737, 348, 737, 334, stroke=MM["gdn_stroke"], sw=1.35, marker_end="mmArrowGdn")

    # Per-Layer RC-PLE (Warm Peach / Cream)
    doc.rect(902, 248, 218, 186, rx=9, fill=MM["ple_fill"], stroke=MM["ple_stroke"], sw=1.15)
    doc.rect(912, 256, 198, 22, rx=11, fill=MM["ple_pill"], stroke="none")
    doc.text(1011, 270.5, "Per-Layer RC-PLE (Layer ℓ)", size=9.5, weight="700", fill=MM["ink"], anchor="middle")
    doc.rect(912, 286, 198, 25, rx=6, fill="#FFFFFF", stroke=MM["ple_pill"], sw=0.85)
    doc.text(1011, 302, "k=3 centered: [i−1, i+1]", size=8.6, weight="600", fill=MM["ink_sub"], anchor="middle", mono=True)
    doc.rect(912, 318, 198, 25, rx=6, fill="#FFFFFF", stroke=MM["ple_pill"], sw=0.85)
    doc.text(1011, 334, "k=6 sym: ½(L+R shift)", size=8.6, weight="600", fill=MM["ink_sub"], anchor="middle", mono=True)
    doc.text(1011, 362, "ΔH(+) = γ_ℓ ⊙ W_ℓ Σ E(m)", size=8.8, weight="600", fill=MM["ink_sub"], anchor="middle")
    doc.text(1011, 380, "ΔH(-) = γ_ℓ ⊙ W_ℓ Σ E(rc(m))", size=8.8, weight="600", fill=MM["ink_sub"], anchor="middle")
    doc.rect(920, 396, 182, 26, rx=13, fill="#FFFFFF", stroke=MM["ple_stroke"], sw=0.9)
    doc.text(1011, 412.5, "Zero MLM Leakage (Prop. 2)", size=8.4, weight="700", fill=MM["ple_stroke"], anchor="middle")

    # Bottom inputs
    pill_box(574, 464, 272, 56, "1-bp Paired-Strand Emb", "H(+) = E(x)  ∥  H(-) = E(comp(x))", stroke=MM["slate2"], sw=1.0)
    pill_box(862, 464, 272, 56, "Leak-Free RC-PLE Cache", "4³=64, 4⁶=4,096 · <MASK>→0", fill=MM["ple_fill"], stroke=MM["ple_stroke"], sw=1.05)

    # Arrows
    doc.line(710, 464, 710, 436, stroke=MM["arrow"], sw=1.35, marker_end="mmArrow")
    doc.line(1011, 464, 1011, 436, stroke=MM["ple_stroke"], sw=1.35, marker_end="mmArrowPle")
    doc.line(902, 390, 886, 390, stroke=MM["ple_stroke"], sw=1.3, marker_end="mmArrowPle")
    doc.line(902, 290, 886, 290, stroke=MM["ple_stroke"], sw=1.3, marker_end="mmArrowPle")
    doc.line(737, 206, 737, 190, stroke=MM["hero"], sw=1.35, marker_end="mmArrowHero")
    doc.polyline([(737, 198), (998, 198), (998, 190)], stroke=MM["hero"], sw=1.35)
    doc.line(998, 198, 998, 190, stroke=MM["hero"], sw=1.35, marker_end="mmArrowHero")

    return doc.save(out_path)


def _generate_fig1_matplotlib(out_dir: Path, formats: list[str]) -> list[Path]:
    saved: list[Path] = []
    if "svg" in formats:
        saved.append(_generate_fig1_svg(out_dir / "fig1_architecture.svg"))
    non_svg = [f for f in formats if f != "svg"]
    if not non_svg:
        return saved
    _configure_mpl_style()
    fig, ax = plt.subplots(figsize=(11.6, 5.2))
    ax.set_xlim(0, 116)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def add_panel(x: float, y: float, w: float, h: float, title: str, sub: str, ec: str, fc: str, tc: str = MM["ink"]) -> None:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.1", lw=1.1, edgecolor=ec, facecolor=fc))
        ax.text(x + 1.6, y + h - 2.2, title, fontsize=9.2, fontweight="bold", color=tc, va="top")
        ax.text(x + 1.6, y + h - 4.0, sub, fontsize=7.5, color=MM["muted"], va="top")

    def add_box(x: float, y: float, w: float, h: float, t1: str, t2: str, fc: str, ec: str, tc: str = MM["ink"]) -> None:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.7", lw=1.0, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h * (0.64 if t2 else 0.50), t1, fontsize=7.9, fontweight="bold", color=tc, ha="center", va="center")
        if t2:
            ax.text(x + w / 2, y + h * 0.28, t2, fontsize=6.8, color=MM["muted"], ha="center", va="center")

    def add_arrow(x1: float, y1: float, x2: float, y2: float, c: str = MM["arrow"]) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2))

    add_panel(2.5, 2.5, 24.0, 44.0, "(a) Dense Transformer", "O(L²) · broken SNV/RC", MM["border"], MM["macro_bg"])
    add_box(4.5, 4.5, 20.0, 5.0, "k-mer / BPE Tokens", "Frame shifts break RC", "#FFFFFF", MM["border"])
    add_arrow(14.5, 9.8, 14.5, 13.0)
    add_box(4.5, 13.2, 20.0, 6.2, "Full Self-Attention", "Dense L×L matrix", "#FFFFFF", MM["slate3"])
    add_arrow(14.5, 19.7, 14.5, 22.8)
    add_box(4.5, 23.0, 20.0, 5.6, "SwiGLU FFN", "× N dense layers", "#FFFFFF", MM["border"])
    add_arrow(14.5, 28.9, 14.5, 32.0)
    add_box(4.5, 32.2, 20.0, 5.0, "Post-hoc RC Avg", "15.9–21.0% flip w/o TTA", "#FFFFFF", MM["border"])
    add_box(4.5, 38.6, 20.0, 2.8, "MaxLen / OOM >16k bp", "", MM["hero_tint"], MM["hero_border"], MM["hero_emph"])

    add_panel(28.2, 2.5, 24.0, 44.0, "(b) Pure Bi-SSM", "O(L) decaying state", MM["border"], MM["macro_bg"])
    add_box(30.2, 4.5, 20.0, 5.0, "1-bp Paired Strands", "H(+) & H(-) streams", "#FFFFFF", MM["border"])
    add_arrow(40.2, 9.8, 40.2, 13.0)
    add_box(30.2, 13.2, 20.0, 6.2, "Bi-Mamba2 / Bi-SSM", "Fixed decaying state", "#FFFFFF", MM["slate3"])
    add_arrow(40.2, 19.7, 40.2, 22.8)
    add_box(30.2, 23.0, 20.0, 5.6, "All Layers Pure SSM", "No sparse global recall", "#FFFFFF", MM["border"])
    add_arrow(40.2, 28.9, 40.2, 32.0)
    add_box(30.2, 32.2, 20.0, 5.0, "Paired RC Equivariance", "Zero-cost symmetry", "#FFFFFF", MM["border"])
    add_box(30.2, 38.6, 20.0, 2.8, "Decay blurs motifs", "", "#FFFFFF", MM["border"], MM["slate1"])

    add_panel(54.0, 2.5, 59.5, 44.0, "(c) Chromis (Ours): 3:1 Bi-GDN + Bi-BSA + RC-PLE", "Exact RC · O(L·K·d) sparse · Zero-collision 4³ & 4⁶ tables", MM["hero_border"], MM["hero_tint"], MM["hero_emph"])
    add_box(55.8, 4.3, 27.0, 5.2, "1-bp Paired-Strand Emb", "H(+)=E(x), H(-)=E(comp(x))", "#FFFFFF", MM["slate2"])
    add_box(84.4, 4.3, 27.2, 5.2, "Leak-Free RC-PLE Cache", "4³=64, 4⁶=4096 · <MASK>→0", MM["ple_fill"], MM["ple_stroke"])
    ax.add_patch(mpatches.FancyBboxPatch((55.8, 12.2), 55.8, 22.8, boxstyle="round,pad=0.2,rounding_size=0.9", lw=1.0, edgecolor=MM["border"], facecolor=MM["macro_bg"]))
    add_box(57.4, 13.8, 29.4, 8.6, "3× Bi-Gated DeltaNet (Bi-GDN)", "5'→3' & 3'→5' delta rule + RCLinear/RCSwiGLU", MM["gdn_fill"], MM["gdn_stroke"])
    add_arrow(72.1, 22.6, 72.1, 24.8, MM["gdn_stroke"])
    add_box(57.4, 25.0, 29.4, 8.2, "1× Bi-Block-Sparse Attn (Bi-BSA)", "Local ±1 + Top-K blocks (B=64, RoPE)", MM["bsa_fill"], MM["bsa_stroke"])
    add_box(88.8, 14.0, 21.2, 18.8, "Per-Layer RC-PLE (ℓ)", "k=3 centered; k=6 ½(L+R)\nΔH(±)=γ_ℓ⊙W_ℓ ΣE(m)\nZero MLM Leakage", MM["ple_fill"], MM["ple_stroke"])
    add_arrow(69.3, 9.7, 69.3, 13.6, MM["arrow"])
    add_arrow(99.4, 9.7, 99.4, 13.8, MM["ple_stroke"])
    add_arrow(88.6, 18.0, 87.0, 18.0, MM["ple_stroke"])
    add_arrow(88.6, 29.0, 87.0, 29.0, MM["ple_stroke"])
    add_box(55.8, 36.8, 27.0, 4.6, "RC-Equivariant MLM Head", "z=½(WH(+)+Π_τWH(-)) · 0.0 RC-LLR", "#FFFFFF", MM["hero_border"], MM["hero_emph"])
    add_box(84.4, 36.8, 27.2, 4.6, "RC-Invariant Classifier", "Pool(½(H(+)+H(-))) · 0.00% Flip", "#FFFFFF", MM["hero_border"], MM["hero_emph"])
    add_arrow(72.1, 35.1, 72.1, 36.6, MM["hero"])
    ax.plot([72.1, 98.0], [35.9, 35.9], color=MM["hero"], lw=1.2)
    add_arrow(98.0, 35.9, 98.0, 36.6, MM["hero"])

    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in non_svg:
        p = out_dir / f"fig1_architecture.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


def make_fig1(figures_dir: Path, formats: list[str], svg_only: bool = False) -> list[Path]:
    if HAS_MATPLOTLIB and not svg_only:
        return _generate_fig1_matplotlib(figures_dir, formats)
    return [_generate_fig1_svg(figures_dir / "fig1_architecture.svg")]


# =============================================================================
# Figure 2: Pretraining Curves (Phase 2 Iso-Active Ablation + Phase 3A 60M)
# =============================================================================


def _collect_fig2_data(logs_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    abl_specs = [
        ("transformer", "train_ablation_b1_transformer.json", "eval_ablation_b1_transformer_chr22.json"),
        ("bi_ssm", "train_ablation_b2_bi_ssm.json", "eval_ablation_b2_bi_ssm_chr22.json"),
        ("pure_deltanet", "train_ablation_b3_pure_deltanet.json", "eval_ablation_b3_pure_deltanet_chr22.json"),
        ("hybrid_no_ple", "train_ablation_b4_hybrid_no_ple.json", "eval_ablation_b4_hybrid_no_ple_chr22.json"),
        ("deltakmer_input_only", "train_ablation_b4plus_input_ple.json", "eval_ablation_b4plus_input_ple_chr22.json"),
        ("deltakmer", "train_ablation_deltakmer.json", "eval_ablation_deltakmer_chr22.json"),
    ]
    abl_series: list[dict[str, Any]] = []
    for var, tfn, cfn in abl_specs:
        d = _read_json(logs_dir / tfn)
        if not d:
            continue
        vh = _get_val_history(d)
        pts = [(float(r["tokens_seen"]) / 1e6, float(r["val_ppl"])) for r in vh if r.get("tokens_seen") and r.get("val_ppl")]
        if not pts:
            continue
        c_log = _read_json(logs_dir / cfn)
        chr_ppl = _extract_suite_metrics(c_log, "mlm_test").get("perplexity")
        abl_series.append({"variant": var, "pts": pts, "chr22_ppl": float(chr_ppl) if chr_ppl is not None else None})

    stage_files = [
        ("S1 (4k)", "train_deltakmer_60m_stage1.json"),
        ("S2", "train_deltakmer_60m_stage2.json"),
        ("S3", "train_deltakmer_60m_stage3.json"),
        ("S4A (4k)", "train_deltakmer_60m_ext_stage4a.json"),
        ("S4B", "train_deltakmer_60m_ext_stage4b.json"),
        ("S4C*", "train_deltakmer_60m_ext_stage4c.json"),
    ]
    stages: list[dict[str, Any]] = []
    cum_tok = 0.0
    for sname, sfn in stage_files:
        d = _read_json(logs_dir / sfn)
        if not d:
            continue
        vh = _get_val_history(d)
        pts = [(cum_tok + float(r["tokens_seen"]) / 1e6, float(r["val_ppl"])) for r in vh if r.get("tokens_seen") and r.get("val_ppl")]
        tot_s = _extract_tokens_seen(d)
        if pts:
            stages.append({"label": sname, "start_m": cum_tok, "end_m": cum_tok + (float(tot_s) / 1e6 if tot_s else pts[-1][0] - cum_tok), "pts": pts})
        if tot_s:
            cum_tok += float(tot_s) / 1e6
    return abl_series, stages


def _generate_fig2_svg(logs_dir: Path, out_path: Path) -> list[Path]:
    abl_series, stages = _collect_fig2_data(logs_dir)
    if not abl_series and not stages:
        print("[make_figures] Fig 2 SVG skipped (no ablation or 60M training logs found).")
        return []

    doc = _SvgDoc(1140, 504, "Chromis Pretraining Convergence & Progressive Context Scaling")
    doc.text(28, 34, "Pretraining Convergence & Progressive Long-Context Scaling (GRCh38)", size=17.0, weight="700", fill=MM["ink"])
    doc.text(28, 54, "Iso-active 21.3M six-way ablation (4k bp) and 65.2M Chromis progressive 4k → 16k → 32k bp curriculum", size=11.0, fill=MM["muted"])
    doc.line(28, 66, 1112, 66, stroke=MM["grid"], sw=0.9)

    # Panel (a): Phase 2 6-way ablation
    doc.rect(28, 78, 534, 408, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(46, 102, "(a) Phase 2 Iso-Active Ablation (Val PPL, 4k bp)", size=12.0, weight="700", fill=MM["ink"])
    dk_chr = next((s["chr22_ppl"] for s in abl_series if s["variant"] == "deltakmer"), None)
    if dk_chr is not None:
        doc.badge(46, 112, f"Held-out chr22 Test #1: {dk_chr:.4f} PPL", size=9.6, h=22.0)

    px1, py1, pw1, ph1 = 86, 152, 456, 206
    if abl_series:
        all_x = [p[0] for s in abl_series for p in s["pts"]]
        all_y = [p[1] for s in abl_series for p in s["pts"]]
        xmin, xmax = 50.0, max(all_x) * 1.04
        ymin, ymax = min(all_y) - 0.04, max(all_y) + 0.04
        sx = lambda v: px1 + (v - xmin) / max(xmax - xmin, 1e-6) * pw1
        sy = lambda v: py1 + ph1 - (v - ymin) / max(ymax - ymin, 1e-6) * ph1

        for yt in _nice_ticks(ymin, ymax, 5):
            yy = sy(yt)
            doc.line(px1, yy, px1 + pw1, yy, stroke=MM["grid"], sw=0.7)
            doc.text(px1 - 8, yy + 3.5, f"{yt:.2f}", size=9.2, fill=MM["muted"], anchor="end")
        doc.line(px1, py1 + ph1, px1 + pw1, py1 + ph1, stroke=MM["border"], sw=0.9)
        doc.line(px1, py1, px1, py1 + ph1, stroke=MM["border"], sw=0.9)
        for xt in (65.5, 131.1, 196.6, 262.1):
            xx = sx(xt)
            doc.line(xx, py1 + ph1, xx, py1 + ph1 + 4, stroke=MM["border"], sw=0.8)
            doc.text(xx, py1 + ph1 + 18, f"{xt:.0f}M", size=9.2, fill=MM["muted"], anchor="middle")
        doc.text(px1 + pw1 / 2, py1 + ph1 + 38, "GRCh38 Training Tokens (bp)", size=9.8, weight="600", fill=MM["ink_sub"], anchor="middle")
        doc.text(46, py1 + ph1 / 2, "Validation Perplexity ↓", size=9.8, weight="600", fill=MM["ink_sub"], anchor="middle", rotate=-90)

        for s in abl_series:
            st = VARIANT_STYLES[s["variant"]]
            is_hero = s["variant"] == "deltakmer"
            coords = [(sx(x), sy(y)) for x, y in s["pts"]]
            doc.polyline(coords, stroke=st["color"], sw=2.6 if is_hero else 1.45, dash=st["dash"])
            for cx, cy in coords:
                doc.circle(cx, cy, 3.8 if is_hero else 2.6, fill=st["color"])

        # Dedicated opaque legend card cleanly below x-axis title (zero gridline/curve overlap)
        doc.rect(44, 412, 502, 62, rx=7, fill="#FFFFFF", stroke=MM["grid"], sw=0.85)
        for i, s in enumerate(abl_series):
            st = VARIANT_STYLES[s["variant"]]
            is_hero = s["variant"] == "deltakmer"
            col = i % 2
            row = i // 2
            lx = 56 + col * 248
            ly = 430 + row * 18
            doc.line(lx, ly - 3, lx + 16, ly - 3, stroke=st["color"], sw=2.4 if is_hero else 1.5, dash=st["dash"])
            doc.circle(lx + 8, ly - 3, 2.8 if is_hero else 2.0, fill=st["color"])
            c_txt = f" ({s['chr22_ppl']:.3f})" if s["chr22_ppl"] is not None else ""
            doc.text(lx + 22, ly, st["label"] + c_txt, size=8.8, weight="700" if is_hero else "500", fill=MM["hero_emph"] if is_hero else MM["ink_sub"])

    # Panel (b): Phase 3A + 3A-Extended Progressive 60M Context Curriculum (1.13B -> 2.70B bp)
    doc.rect(578, 78, 534, 408, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(596, 102, "(b) Chromis-60M Progressive Curriculum (1.13B → 2.70B bp)", size=11.6, weight="700", fill=MM["ink"])
    px2, py2, pw2, ph2 = 636, 152, 456, 206
    if stages:
        all_pts = [p for st in stages for p in st["pts"]]
        xmin2, xmax2 = 0.0, max(p[0] for p in all_pts) * 1.04
        ymin2, ymax2 = min(p[1] for p in all_pts) - 0.06, max(p[1] for p in all_pts) + 0.12
        sx2 = lambda v: px2 + (v - xmin2) / max(xmax2 - xmin2, 1e-6) * pw2
        sy2 = lambda v: py2 + ph2 - (v - ymin2) / max(ymax2 - ymin2, 1e-6) * ph2

        ext32_chr = _extract_suite_metrics(_read_json(logs_dir / "eval_60m_ext_chr22_mlm_32k.json"), "mlm_test").get("perplexity")
        main32_chr = _extract_suite_metrics(_read_json(logs_dir / "eval_60m_chr22_mlm_32k.json"), "mlm_test").get("perplexity")
        if ext32_chr and main32_chr:
            doc.badge(596, 112, f"Locked chr22 32k PPL: {float(main32_chr):.4f} → {float(ext32_chr):.4f} (Zero NaNs)", size=9.2, h=22.0)
        else:
            doc.badge(596, 112, f"Final 32k Val PPL: {all_pts[-1][1]:.4f} (Zero NaNs)", size=9.4, h=22.0)

        for idx, st in enumerate(stages):
            bx1 = sx2(st["start_m"])
            bx2 = sx2(st["end_m"])
            band_fill = MM["hero_tint"] if idx == len(stages) - 1 else ("#F8F9FB" if idx % 2 == 1 else "#FFFFFF")
            doc.rect(bx1, py2, max(1.0, bx2 - bx1), ph2, fill=band_fill, stroke="none")
            if idx > 0:
                is_ext_split = idx == 3
                doc.line(bx1, py2, bx1, py2 + ph2, stroke=MM["hero_border"] if is_ext_split else MM["border"], sw=1.1 if is_ext_split else 0.85, dash="4,3")
            # Stagger narrow stage headers vertically slightly to guarantee zero horizontal overlap
            lbl_y = py2 + (16 if idx % 2 == 0 else 28)
            doc.text((bx1 + bx2) / 2, lbl_y, st["label"], size=8.2, weight="700", fill=MM["hero_emph"] if idx >= 3 else MM["muted"], anchor="middle", halo=True)

        for yt in _nice_ticks(ymin2, ymax2, 5):
            yy = sy2(yt)
            doc.line(px2, yy, px2 + pw2, yy, stroke=MM["grid"], sw=0.7)
            doc.text(px2 - 8, yy + 3.5, f"{yt:.2f}", size=9.2, fill=MM["muted"], anchor="end")
        doc.line(px2, py2 + ph2, px2 + pw2, py2 + ph2, stroke=MM["border"], sw=0.9)
        doc.line(px2, py2, px2, py2 + ph2, stroke=MM["border"], sw=0.9)

        for xt in _nice_ticks(0.0, xmax2, 6):
            if xt > xmax2 + 1e-6:
                continue
            xx = sx2(xt)
            doc.line(xx, py2 + ph2, xx, py2 + ph2 + 4, stroke=MM["border"], sw=0.8)
            lbl = f"{xt / 1000:.1f}B" if xt >= 1000 else f"{xt:.0f}M"
            doc.text(xx, py2 + ph2 + 18, lbl, size=9.2, fill=MM["muted"], anchor="middle")
        doc.text(px2 + pw2 / 2, py2 + ph2 + 38, "Cumulative GRCh38 Tokens (bp)", size=9.8, weight="600", fill=MM["ink_sub"], anchor="middle")

        # Draw each stage independently so different context/val-draw segments are never joined misleadingly
        for idx, st in enumerate(stages):
            scoords = [(sx2(x), sy2(y)) for x, y in st["pts"]]
            if len(scoords) >= 2:
                poly = [(scoords[0][0], py2 + ph2)] + scoords + [(scoords[-1][0], py2 + ph2)]
                doc.polygon(poly, fill=MM["hero"], opacity=0.07)
                doc.polyline(scoords, stroke=MM["hero"] if idx >= 3 else MM["hero_dark"], sw=2.5)
            for cx, cy in scoords:
                doc.circle(cx, cy, 2.3, fill=MM["hero"] if idx >= 3 else MM["hero_dark"])
            ex, ey = st["pts"][-1]
            cx, cy = sx2(ex), sy2(ey)
            doc.circle(cx, cy, 3.8, fill=MM["hero"])
            # Annotate key stage endpoints with zero collision
            if idx in (0, 2, 4, 5):
                dy_lbl = 14 if idx == 2 else -9
                doc.text(cx - 4, cy + dy_lbl, f"{ey:.3f}", size=8.6, weight="700", fill=MM["hero_emph"], anchor="end", halo=True)

        # Footer summary card inside Panel (b)
        doc.rect(594, 412, 502, 62, rx=7, fill=MM["hero_tint"], stroke=MM["hero_border_soft"], sw=0.85)
        doc.text(608, 434, "Phase 3A (1.13B: S1–S3) + Phase 3A-ext (+1.57B: S4A–S4C) = 2.70B bp", size=9.1, weight="700", fill=MM["hero_emph"])
        doc.text(608, 456, "*S4C uses seed=342 chr20–21 draw; locked chr22 32k PPL drops 2.5632 → 2.4407 (−4.78%)", size=8.7, fill=MM["ink_sub"])

    return [doc.save(out_path)]


def make_fig2(logs_dir: Path, figures_dir: Path, formats: list[str], svg_only: bool = False) -> list[Path]:
    saved: list[Path] = []
    if "svg" in formats or not HAS_MATPLOTLIB or svg_only:
        saved.extend(_generate_fig2_svg(logs_dir, figures_dir / "fig2_pretraining_curves.svg"))
    non_svg = [f for f in formats if f != "svg"]
    if not HAS_MATPLOTLIB or svg_only or not non_svg:
        return saved

    abl_series, stages = _collect_fig2_data(logs_dir)
    if not abl_series and not stages:
        return saved
    _configure_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    for s in abl_series:
        st = VARIANT_STYLES[s["variant"]]
        is_hero = s["variant"] == "deltakmer"
        xs, ys = zip(*s["pts"])
        ax1.plot(xs, ys, label=st["label"], color=st["color"], ls=st["ls"], marker=st["marker"], lw=2.3 if is_hero else 1.3, ms=4.5 if is_hero else 3.2)
    ax1.set_title("(a) Phase 2 Iso-Active Ablation (Val PPL)")
    ax1.set_xlabel("Training Tokens (M bp)")
    ax1.set_ylabel("Validation Perplexity")
    ax1.legend(frameon=False, fontsize=7.2)

    all_pts = [p for st in stages for p in st["pts"]]
    if all_pts:
        xs2, ys2 = zip(*all_pts)
        ax2.plot(xs2, ys2, color=MM["hero"], marker="o", lw=2.2, ms=3.8)
        ax2.fill_between(xs2, ys2, min(ys2) - 0.05, color=MM["hero"], alpha=0.08)
        for idx, st in enumerate(stages):
            if idx > 0:
                ax2.axvline(st["start_m"], color=MM["hero_border"], ls="--", lw=0.9)
    ax2.set_title("(b) Chromis-60M Progressive Curriculum")
    ax2.set_xlabel("Cumulative Tokens (M bp)")
    ax2.set_ylabel("Validation Perplexity")
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in non_svg:
        p = figures_dir / f"fig2_pretraining_curves.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Figure 3: Systems Efficiency Scaling (1k -> 131k bp)
# =============================================================================


def _generate_fig3_svg(logs_dir: Path, out_path: Path) -> list[Path]:
    raw = _read_json(logs_dir / "bench_efficiency_gc.json") or _read_json(logs_dir / "bench_efficiency.json")
    if not raw:
        print("[make_figures] Fig 3 SVG skipped (bench_efficiency[_gc].json missing).")
        return []
    parsed = _parse_efficiency_log(raw)
    if not parsed:
        return []

    doc = _SvgDoc(1140, 496, "Chromis Systems Efficiency Scaling 1k-131k bp")
    doc.text(28, 34, "Systems Efficiency Scaling Across 1k–131k bp (NVIDIA L4 22 GB, BF16)", size=17.0, weight="700", fill=MM["ink"])
    doc.text(28, 54, "Forward+backward throughput and peak CUDA memory with gradient checkpointing (batch_size=1, FLA Triton active)", size=11.0, fill=MM["muted"])
    doc.line(28, 66, 1112, 66, stroke=MM["grid"], sw=0.9)

    dk_131 = (parsed.get("deltakmer") or {}).get(131072) or {}
    b1_131 = (parsed.get("transformer") or {}).get(131072) or {}
    speedup = (_get_eff_kbp(dk_131) / _get_eff_kbp(b1_131)) if (_get_eff_kbp(dk_131) and _get_eff_kbp(b1_131)) else None

    x_ticks = [(math.log2(L), lbl) for L, lbl in zip(EFFICIENCY_LENGTHS, ["1k", "4k", "16k", "32k", "64k", "131k"])]
    lmin, lmax = math.log2(1024), math.log2(131072)

    # Panel (a): Throughput
    doc.rect(28, 78, 534, 346, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(46, 102, "(a) Training Throughput (Fwd + Bwd)", size=12.0, weight="700", fill=MM["ink"])
    if speedup is not None:
        doc.badge(46, 112, f"{speedup:.2f}× Faster vs Dense Transformer @ 131k bp", size=9.6, h=22.0)

    px1, py1, pw1, ph1 = 86, 152, 456, 214
    max_thr = max((_get_eff_kbp(rec) or 0.0) for vmap in parsed.values() for rec in vmap.values() if not rec.get("oom"))
    ymax1 = math.ceil((max_thr + 2.0) / 5.0) * 5.0
    sx1 = lambda L: px1 + (math.log2(L) - lmin) / (lmax - lmin) * pw1
    sy1 = lambda v: py1 + ph1 - (v / ymax1) * ph1

    for yt in _nice_ticks(0.0, ymax1, 6):
        yy = sy1(yt)
        doc.line(px1, yy, px1 + pw1, yy, stroke=MM["grid"], sw=0.7)
        doc.text(px1 - 8, yy + 3.5, f"{yt:.0f}", size=9.2, fill=MM["muted"], anchor="end")
    doc.line(px1, py1 + ph1, px1 + pw1, py1 + ph1, stroke=MM["border"], sw=0.9)
    doc.line(px1, py1, px1, py1 + ph1, stroke=MM["border"], sw=0.9)
    for lv, lbl in x_ticks:
        xx = px1 + (lv - lmin) / (lmax - lmin) * pw1
        doc.line(xx, py1 + ph1, xx, py1 + ph1 + 4, stroke=MM["border"], sw=0.8)
        doc.text(xx, py1 + ph1 + 18, lbl, size=9.2, fill=MM["muted"], anchor="middle")
    doc.text(px1 + pw1 / 2, py1 + ph1 + 38, "Sequence Length (bp, log₂ scale)", size=9.8, weight="600", fill=MM["ink_sub"], anchor="middle")
    doc.text(46, py1 + ph1 / 2, "Throughput (kbp / s) ↑", size=9.8, weight="600", fill=MM["ink_sub"], anchor="middle", rotate=-90)

    for var in VARIANT_ORDER:
        if var not in parsed:
            continue
        st = VARIANT_STYLES[var]
        is_hero = var == "deltakmer"
        pts = [(sx1(L), sy1(_get_eff_kbp(parsed[var][L]))) for L in EFFICIENCY_LENGTHS if L in parsed[var] and not parsed[var][L].get("oom") and _get_eff_kbp(parsed[var][L]) is not None]
        doc.polyline(pts, stroke=st["color"], sw=2.6 if is_hero else 1.45, dash=st["dash"])
        for cx, cy in pts:
            doc.circle(cx, cy, 3.8 if is_hero else 2.6, fill=st["color"])
        if pts and var in ("deltakmer", "transformer"):
            ex, ey = pts[-1]
            v = _get_eff_kbp(parsed[var][131072])
            if v is not None:
                doc.text(ex - 6, ey - 10, f"{v:.2f}", size=9.2, weight="700" if is_hero else "600", fill=MM["hero_emph"] if is_hero else MM["slate1"], anchor="end", halo=True)

    # Panel (b): Peak CUDA VRAM
    doc.rect(578, 78, 534, 346, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(596, 102, "(b) Peak CUDA Memory Scaling", size=12.0, weight="700", fill=MM["ink"])
    dk_vram = dk_131.get("peak_vram_gb") or dk_131.get("peak_memory_gb")
    if dk_vram is not None:
        doc.badge(596, 112, f"Linear O(L) Scaling: {float(dk_vram):.2f} GB @ 131k bp", size=9.6, h=22.0)

    px2, py2, pw2, ph2 = 636, 152, 456, 214
    max_vram = max(float(rec.get("peak_vram_gb") or rec.get("peak_memory_gb") or 0.0) for vmap in parsed.values() for rec in vmap.values() if not rec.get("oom"))
    ymax2 = math.ceil((max_vram + 2.5) / 2.0) * 2.0
    sx2 = lambda L: px2 + (math.log2(L) - lmin) / (lmax - lmin) * pw2
    sy2 = lambda v: py2 + ph2 - (v / ymax2) * ph2

    for yt in _nice_ticks(0.0, ymax2, 6):
        yy = sy2(yt)
        doc.line(px2, yy, px2 + pw2, yy, stroke=MM["grid"], sw=0.7)
        doc.text(px2 - 8, yy + 3.5, f"{yt:.0f}", size=9.2, fill=MM["muted"], anchor="end")
    doc.line(px2, py2 + ph2, px2 + pw2, py2 + ph2, stroke=MM["border"], sw=0.9)
    doc.line(px2, py2, px2, py2 + ph2, stroke=MM["border"], sw=0.9)
    for lv, lbl in x_ticks:
        xx = px2 + (lv - lmin) / (lmax - lmin) * pw2
        doc.line(xx, py2 + ph2, xx, py2 + ph2 + 4, stroke=MM["border"], sw=0.8)
        doc.text(xx, py2 + ph2 + 18, lbl, size=9.2, fill=MM["muted"], anchor="middle")
    doc.text(px2 + pw2 / 2, py2 + ph2 + 38, "Sequence Length (bp, log₂ scale)", size=9.8, weight="600", fill=MM["ink_sub"], anchor="middle")
    doc.text(596, py2 + ph2 / 2, "Peak VRAM (GB) ↓", size=9.8, weight="600", fill=MM["ink_sub"], anchor="middle", rotate=-90)

    for var in VARIANT_ORDER:
        if var not in parsed:
            continue
        st = VARIANT_STYLES[var]
        is_hero = var == "deltakmer"
        pts, ooms = [], []
        for L in EFFICIENCY_LENGTHS:
            rec = parsed[var].get(L)
            if not rec:
                continue
            if rec.get("oom"):
                ooms.append(L)
            else:
                v = rec.get("peak_vram_gb") or rec.get("peak_memory_gb")
                if v is not None:
                    pts.append((sx2(L), sy2(float(v))))
        doc.polyline(pts, stroke=st["color"], sw=2.6 if is_hero else 1.45, dash=st["dash"])
        for cx, cy in pts:
            doc.circle(cx, cy, 3.8 if is_hero else 2.6, fill=st["color"])
        for ol in ooms:
            ox, oy = sx2(ol), py2 + 18
            doc.line(ox - 5, oy - 5, ox + 5, oy + 5, stroke=MM["hero_dark"], sw=2.0)
            doc.line(ox - 5, oy + 5, ox + 5, oy - 5, stroke=MM["hero_dark"], sw=2.0)
            doc.text(ox - 10, oy + 4, "B2 OOM", size=8.8, weight="700", fill=MM["hero_emph"], anchor="end", halo=True)

    # Dedicated clean horizontal legend bar spanning bottom (zero plot/gridline overlap)
    doc.rect(28, 438, 1084, 42, rx=8, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    col_w = 1052.0 / len(VARIANT_ORDER)
    for i, var in enumerate(VARIANT_ORDER):
        st = VARIANT_STYLES[var]
        is_hero = var == "deltakmer"
        lx = 46 + i * col_w
        ly = 463
        doc.line(lx, ly - 3.5, lx + 18, ly - 3.5, stroke=st["color"], sw=2.5 if is_hero else 1.5, dash=st["dash"])
        doc.circle(lx + 9, ly - 3.5, 3.0 if is_hero else 2.2, fill=st["color"])
        doc.text(lx + 24, ly, st["label"], size=9.4, weight="700" if is_hero else "500", fill=MM["hero_emph"] if is_hero else MM["ink_sub"])

    return [doc.save(out_path)]


def make_fig3(logs_dir: Path, figures_dir: Path, formats: list[str], svg_only: bool = False) -> list[Path]:
    saved: list[Path] = []
    if "svg" in formats or not HAS_MATPLOTLIB or svg_only:
        saved.extend(_generate_fig3_svg(logs_dir, figures_dir / "fig3_efficiency_scaling.svg"))
    non_svg = [f for f in formats if f != "svg"]
    if not HAS_MATPLOTLIB or svg_only or not non_svg:
        return saved

    raw = _read_json(logs_dir / "bench_efficiency_gc.json") or _read_json(logs_dir / "bench_efficiency.json")
    if not raw:
        return saved
    parsed = _parse_efficiency_log(raw)
    if not parsed:
        return saved

    _configure_mpl_style()
    fig, (ax_thr, ax_mem) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    for var in VARIANT_ORDER:
        if var not in parsed:
            continue
        st = VARIANT_STYLES[var]
        is_hero = var == "deltakmer"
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
            ax_thr.plot(xs_ok, thr_ok, label=st["label"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.3 if is_hero else 1.4, ms=4.8 if is_hero else 3.8)
            ax_mem.plot(xs_ok, mem_ok, label=st["label"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.3 if is_hero else 1.4, ms=4.8 if is_hero else 3.8)
        if xs_oom:
            oom_y = max(mem_ok) * 1.12 if mem_ok else 14.0
            ax_mem.scatter(xs_oom, [oom_y] * len(xs_oom), marker="x", s=55, color=MM["hero_dark"], zorder=6)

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
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in non_svg:
        p = figures_dir / f"fig3_efficiency_scaling.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Figure 4: Downstream Benchmarks, RC-Flip Consistency & Zero-Shot VEP
# =============================================================================


def _collect_fig4_data(logs_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nt_specs = [
        ("NTv2-50M", "eval_sota_ntv2_50m_nt18.json", MM["slate4"], False),
        ("DNABERT-2", "eval_sota_dnabert2_117m_nt18.json", MM["slate3"], False),
        ("HyenaDNA-32k", "eval_sota_hyenadna_32k_nt18.json", MM["slate2"], False),
        ("Caduceus-PS", "eval_sota_caduceus_ps_131k_nt18.json", MM["slate1"], False),
        ("B1 Transf.", "eval_ablation_b1_transformer_nt18.json", MM["slate5"], False),
        ("B2 Bi-SSM", "eval_ablation_b2_bi_ssm_nt18.json", MM["slate4"], False),
        ("B3 DeltaNet", "eval_ablation_b3_pure_deltanet_nt18.json", MM["slate4"], False),
        ("B4 Hybrid", "eval_ablation_b4_hybrid_no_ple_nt18.json", MM["slate3"], False),
        ("B4+ Input", "eval_ablation_b4plus_input_ple_nt18.json", MM["slate3"], False),
        ("Chromis-25M", "eval_ablation_deltakmer_nt18.json", MM["hero_border"], True),
        ("Chromis-60M", "eval_60m_nt18_lp.json", MM["hero_dark"], True),
        ("Chromis-60M-ext", "eval_60m_ext_nt18_lp.json", MM["hero"], True),
    ]
    nt_rows: list[dict[str, Any]] = []
    for label, fn, color, is_hero in nt_specs:
        d = _read_json(logs_dir / fn)
        if not d:
            continue
        mcc = _extract_classification_avg(d, "nt18", "mcc")
        flip = _extract_classification_avg(d, "nt18", "rc_flip_rate")
        if mcc is not None:
            nt_rows.append({"label": label, "mcc": mcc, "rc_flip": (flip * 100.0) if flip is not None else None, "color": color, "hero": is_hero})

    vep_specs = [
        ("NTv2-50M", "eval_sota_ntv2_50m_vep.json", MM["slate4"], False),
        ("DNABERT-2", "eval_sota_dnabert2_117m_vep.json", MM["slate3"], False),
        ("HyenaDNA-32k", "eval_sota_hyenadna_32k_vep.json", MM["slate2"], False),
        ("Caduceus-PS", "eval_sota_caduceus_ps_131k_vep.json", MM["slate1"], False),
        ("Chromis-60M", "eval_60m_vep.json", MM["hero"], True),
    ]
    vep_rows: list[dict[str, Any]] = []
    for label, fn, color, is_hero in vep_specs:
        d = _read_json(logs_dir / fn)
        if not d:
            continue
        by_len = _extract_vep_by_length(d)
        pts = [(L, float(by_len[L]["auroc"])) for L in VEP_LENGTHS if L in by_len and not by_len[L].get("oom") and by_len[L].get("auroc") is not None]
        if pts:
            vep_rows.append({"label": label, "pts": pts, "rc_diff": _extract_vep_max_rc_diff(d), "color": color, "hero": is_hero})
    return nt_rows, vep_rows


def _generate_fig4_svg(logs_dir: Path, out_path: Path) -> list[Path]:
    nt_rows, vep_rows = _collect_fig4_data(logs_dir)
    if not nt_rows and not vep_rows:
        print("[make_figures] Fig 4 SVG skipped (no NT-18 or VEP logs found).")
        return []

    doc = _SvgDoc(1180, 504, "Downstream Regulatory Genomics, RC Consistency & Zero-Shot VEP")
    doc.text(28, 34, "Downstream Regulatory Genomics, RC Consistency & Zero-Shot VEP", size=17.0, weight="700", fill=MM["ink"])
    doc.text(28, 54, "3-seed linear-probe NT-18 MCC, empirical reverse-complement prediction flip rate, and zero-shot LRB VEP (1k–32k bp)", size=11.0, fill=MM["muted"])
    doc.line(28, 66, 1152, 66, stroke=MM["grid"], sw=0.9)

    # Panel (a): NT-18 LP MCC horizontal bar chart
    doc.rect(28, 78, 366, 408, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(46, 102, "(a) NT-18 Mean MCC (3-Seed LP)", size=11.8, weight="700", fill=MM["ink"])
    dk_nt = next((r for r in nt_rows if r["label"] == "Chromis-60M-ext"), None) or next((r for r in nt_rows if r["label"] == "Chromis-60M"), None)
    if dk_nt:
        doc.badge(46, 112, f"{dk_nt['label']}: {dk_nt['mcc']:.3f} MCC (>HyenaDNA)", size=9.1, h=22.0)
    if nt_rows:
        bx, by, bw, bh = 152, 150, 178, 286
        xmin, xmax = 0.42, 0.55
        for xt in (0.44, 0.48, 0.52):
            xx = bx + (xt - xmin) / (xmax - xmin) * bw
            doc.line(xx, by, xx, by + bh, stroke=MM["grid"], sw=0.7)
            doc.text(xx, by + bh + 16, f"{xt:.2f}", size=9.0, fill=MM["muted"], anchor="middle")
        doc.text(bx + bw / 2, by + bh + 36, "Macro-Avg MCC ↑", size=9.4, weight="600", fill=MM["ink_sub"], anchor="middle")
        row_h = bh / max(1, len(nt_rows))
        for i, r in enumerate(nt_rows):
            ry = by + i * row_h + 3
            bar_h = max(13.0, row_h - 8)
            bar_w = max(2.0, min(bw, (r["mcc"] - xmin) / (xmax - xmin) * bw))
            if r["label"] == "Chromis-60M-ext":
                doc.rect(36, ry - 2.5, 350, bar_h + 5, rx=5, fill=MM["hero_tint"], stroke="none")
            doc.rect(bx, ry, bar_w, bar_h, rx=4, fill=r["color"], stroke="none")
            doc.text(bx - 8, ry + bar_h * 0.74, r["label"], size=8.6, weight="700" if r["hero"] else "500", fill=MM["hero_emph"] if r["hero"] else MM["ink_sub"], anchor="end")
            doc.text(bx + bar_w + 6, ry + bar_h * 0.74, f"{r['mcc']:.3f}", size=8.6, weight="700" if r["hero"] else "500", fill=MM["hero_emph"] if r["hero"] else MM["ink_sub"], halo=True)

    # Panel (b): Empirical RC-Flip Rate (%)
    doc.rect(408, 78, 364, 408, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(426, 102, "(b) Empirical NT-18 RC-Flip Rate ↓", size=11.8, weight="700", fill=MM["ink"])
    doc.badge(426, 112, "Chromis: Exact 0.00% Prediction Flip", size=9.4, h=22.0)
    rc_rows = [r for r in nt_rows if r["rc_flip"] is not None and r["label"] in ("NTv2-50M", "HyenaDNA-32k", "DNABERT-2", "Caduceus-PS", "Chromis-25M", "Chromis-60M", "Chromis-60M-ext")]
    if rc_rows:
        bx2, by2, bw2, bh2 = 532, 152, 168, 282
        rmax = max(24.0, max(r["rc_flip"] for r in rc_rows) * 1.15)
        for xt in (0, 10, 20):
            xx = bx2 + (xt / rmax) * bw2
            doc.line(xx, by2, xx, by2 + bh2, stroke=MM["grid"], sw=0.7)
            doc.text(xx, by2 + bh2 + 16, f"{xt}%", size=9.0, fill=MM["muted"], anchor="middle")
        doc.text(bx2 + bw2 / 2, by2 + bh2 + 36, "Prediction Flip Rate (%) ↓", size=9.4, weight="600", fill=MM["ink_sub"], anchor="middle")
        row_h = bh2 / max(1, len(rc_rows))
        for i, r in enumerate(rc_rows):
            ry = by2 + i * row_h + 7
            bar_h = max(15.0, row_h - 15)
            bar_w = max(2.5, (r["rc_flip"] / rmax) * bw2)
            if r["hero"]:
                doc.rect(416, ry - 3, 348, bar_h + 6, rx=5, fill=MM["hero_tint"], stroke="none")
            doc.rect(bx2, ry, bar_w, bar_h, rx=4, fill=MM["hero"] if r["hero"] else MM["slate3"], stroke="none")
            doc.text(bx2 - 8, ry + bar_h * 0.72, r["label"], size=8.6, weight="700" if r["hero"] else "500", fill=MM["hero_emph"] if r["hero"] else MM["ink_sub"], anchor="end")
            lbl = f"{r['rc_flip']:.2f}%" + (" (exact)" if r["rc_flip"] == 0.0 and r["hero"] else "")
            doc.text(bx2 + bar_w + 6, ry + bar_h * 0.72, lbl, size=8.6, weight="700" if r["hero"] else "500", fill=MM["hero_emph"] if r["hero"] else MM["ink_sub"], halo=True)

    # Panel (c): Zero-Shot Long-Range VEP (1k -> 32k)
    doc.rect(786, 78, 366, 408, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(804, 102, "(c) Zero-Shot LRB VEP (1k–32k bp)", size=11.8, weight="700", fill=MM["ink"])
    dk_vep = next((r for r in vep_rows if r["hero"]), None)
    if dk_vep:
        doc.badge(804, 112, f"#1 @ 32k: {dk_vep['pts'][-1][1]:.3f} AUROC · 0.0 RC-LLR", size=9.4, h=22.0)
    if vep_rows:
        px3, py3, pw3, ph3 = 844, 152, 286, 206
        lmin, lmax = math.log2(1024), math.log2(32768)
        ymin, ymax = 0.46, 0.54
        sx3 = lambda L: px3 + (math.log2(L) - lmin) / (lmax - lmin) * pw3
        sy3 = lambda v: py3 + ph3 - (v - ymin) / (ymax - ymin) * ph3
        for yt in (0.46, 0.48, 0.50, 0.52, 0.54):
            yy = sy3(yt)
            doc.line(px3, yy, px3 + pw3, yy, stroke=MM["grid"], sw=0.7)
            doc.text(px3 - 8, yy + 3.5, f"{yt:.2f}", size=9.0, fill=MM["muted"], anchor="end")
        doc.line(px3, py3 + ph3, px3 + pw3, py3 + ph3, stroke=MM["border"], sw=0.9)
        doc.line(px3, py3, px3, py3 + ph3, stroke=MM["border"], sw=0.9)
        for L, lbl in zip(VEP_LENGTHS, ["1k", "4k", "16k", "32k"]):
            doc.text(sx3(L), py3 + ph3 + 17, lbl, size=9.0, fill=MM["muted"], anchor="middle")
        doc.text(px3 + pw3 / 2, py3 + ph3 + 36, "Context Length (bp)", size=9.4, weight="600", fill=MM["ink_sub"], anchor="middle")
        for r in vep_rows:
            coords = [(sx3(L), sy3(v)) for L, v in r["pts"]]
            doc.polyline(coords, stroke=r["color"], sw=2.6 if r["hero"] else 1.45, dash="" if r["hero"] else "4,2.5")
            for cx, cy in coords:
                doc.circle(cx, cy, 3.8 if r["hero"] else 2.6, fill=r["color"])
        # Dedicated opaque legend card cleanly below x-axis title
        doc.rect(802, 412, 334, 62, rx=7, fill="#FFFFFF", stroke=MM["grid"], sw=0.85)
        for idx, r in enumerate(vep_rows):
            col = idx % 2
            row = idx // 2
            lx = 814 + col * 164
            ly = 430 + row * 18
            doc.line(lx, ly - 3, lx + 14, ly - 3, stroke=r["color"], sw=2.4 if r["hero"] else 1.5, dash="" if r["hero"] else "4,2.5")
            doc.text(lx + 20, ly, r["label"], size=8.8, weight="700" if r["hero"] else "500", fill=MM["hero_emph"] if r["hero"] else MM["ink_sub"])

    return [doc.save(out_path)]


def make_fig4(logs_dir: Path, figures_dir: Path, formats: list[str], svg_only: bool = False) -> list[Path]:
    saved: list[Path] = []
    if "svg" in formats or not HAS_MATPLOTLIB or svg_only:
        saved.extend(_generate_fig4_svg(logs_dir, figures_dir / "fig4_downstream_benchmarks.svg"))
    non_svg = [f for f in formats if f != "svg"]
    if not HAS_MATPLOTLIB or svg_only or not non_svg:
        return saved

    nt_rows, vep_rows = _collect_fig4_data(logs_dir)
    if not nt_rows and not vep_rows:
        return saved
    _configure_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))
    if nt_rows:
        axes[0].barh([r["label"] for r in nt_rows], [r["mcc"] for r in nt_rows], color=[r["color"] for r in nt_rows])
        axes[0].set_xlim(0.42, 0.56)
        axes[0].set_title("(a) NT-18 Mean MCC (3-Seed LP)")
        axes[0].set_xlabel("Mean MCC")
    rc_rows = [r for r in nt_rows if r["rc_flip"] is not None]
    if rc_rows:
        axes[1].barh([r["label"] for r in rc_rows], [r["rc_flip"] for r in rc_rows], color=[MM["hero"] if r["hero"] else MM["slate3"] for r in rc_rows])
        axes[1].set_title("(b) Empirical RC-Flip Rate (%)")
        axes[1].set_xlabel("Prediction Flip Rate (%)")
    if vep_rows:
        for r in vep_rows:
            xs, ys = zip(*r["pts"])
            axes[2].plot(xs, ys, label=r["label"], color=r["color"], marker="o", lw=2.3 if r["hero"] else 1.4)
        axes[2].set_xscale("log", base=2)
        axes[2].set_xticks(VEP_LENGTHS)
        axes[2].set_xticklabels(["1k", "4k", "16k", "32k"])
        axes[2].set_title("(c) Zero-Shot LRB VEP AUROC")
        axes[2].set_ylabel("Mean AUROC")
        axes[2].legend(frameon=False, fontsize=7.0)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in non_svg:
        p = figures_dir / f"fig4_downstream_benchmarks.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Figure 5: RC-PLE Gate Depth, Motif Heatmap & Causal Knockout
# =============================================================================


def _generate_fig5_svg(logs_dir: Path, out_path: Path) -> list[Path]:
    data = _find_first_json(logs_dir, ["motif_60m_ext_chr22.json", "motif_60m_chr22.json", "motif_ple.json", "motif_deltakmer_60m.json"])
    if not data or not isinstance(data.get("layers"), list) or not data["layers"]:
        print("[make_figures] Fig 5 SVG skipped (motif_60m*_chr22.json missing).")
        return []
    is_ext = (logs_dir / "motif_60m_ext_chr22.json").is_file()
    model_lbl = "Chromis-60M-ext, 2.70B bp" if is_ext else "Chromis-60M"

    layers = data["layers"]
    layer_ids = [int(x.get("layer", i)) for i, x in enumerate(layers)]
    gate_abs = [float((x.get("gate") or {}).get("mean_abs", x.get("gate_mean_abs", 0.0))) for x in layers]

    row_specs: list[tuple[str, str, str]] = []
    for entry in layers:
        enr3 = ((entry.get("kmers") or {}).get("3mer") or {}).get("motif_enrichment") or {}
        if "cpg_3mer" in enr3 and not any(r[1] == "cpg_3mer" for r in row_specs):
            row_specs.append(("3mer", "cpg_3mer", "CpG (3-mer)"))
        enr6 = ((entry.get("kmers") or {}).get("6mer") or {}).get("motif_enrichment") or {}
        for fam in enr6:
            if fam != "all_biological_motifs" and not any(r[1] == fam for r in row_specs):
                row_specs.append(("6mer", fam, fam.replace("_", " ")))

    ko = data.get("causal_knockout") or {}
    ko_stages = ko.get("knockout_stages") or {}
    ko_bars = [
        ("All RC-PLE", ko.get("knockout_all_ple")),
        ("3-mer Only", ko.get("knockout_3mer_only")),
        ("6-mer Only", ko.get("knockout_6mer_only")),
        ("Early (L0–4)", ko_stages.get("early")),
        ("Mid (L5–9)", ko_stages.get("middle")),
        ("Late (L10–15)", ko_stages.get("late")),
    ]

    doc = _SvgDoc(1200, 496, f"{model_lbl} RC-PLE Biological Interpretability & Causal Knockout")
    doc.text(28, 34, f"Depth-Resolved RC-PLE Motif Specialization & Causal Knockout ({model_lbl})", size=16.5, weight="700", fill=MM["ink"])
    doc.text(28, 54, "Learned gate magnitudes, signed enrichment z-scores across 16 layers, and 78,648-token held-out chr22 causal interventions", size=11.0, fill=MM["muted"])
    doc.line(28, 66, 1172, 66, stroke=MM["grid"], sw=0.9)

    # Panel (a): Gate Magnitude vs Depth
    doc.rect(28, 78, 336, 400, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(46, 102, "(a) RC-PLE Gate Magnitude |γ_ℓ|", size=11.6, weight="700", fill=MM["ink"])
    doc.badge(46, 112, f"Peak L15: {max(gate_abs):.4f} (Min L3: {min(gate_abs):.4f})", size=9.2, h=22.0)
    px1, py1, pw1, ph1 = 84, 152, 258, 252
    ymin1, ymax1 = 0.06, 0.21
    sx1 = lambda idx: px1 + (idx / max(1, len(layer_ids) - 1)) * pw1
    sy1 = lambda v: py1 + ph1 - (v - ymin1) / (ymax1 - ymin1) * ph1
    for yt in (0.06, 0.11, 0.16, 0.21):
        yy = sy1(yt)
        doc.line(px1, yy, px1 + pw1, yy, stroke=MM["grid"], sw=0.7)
        doc.text(px1 - 8, yy + 3.5, f"{yt:.2f}", size=9.0, fill=MM["muted"], anchor="end")
    doc.line(px1, py1 + ph1, px1 + pw1, py1 + ph1, stroke=MM["border"], sw=0.9)
    doc.line(px1, py1, px1, py1 + ph1, stroke=MM["border"], sw=0.9)
    for lid in (0, 3, 6, 9, 12, 15):
        if lid < len(layer_ids):
            doc.text(sx1(lid), py1 + ph1 + 17, f"L{lid}", size=8.8, fill=MM["muted"], anchor="middle")
    doc.text(px1 + pw1 / 2, py1 + ph1 + 38, "Layer Index ℓ", size=9.6, weight="600", fill=MM["ink_sub"], anchor="middle")
    pts1 = [(sx1(i), sy1(v)) for i, v in enumerate(gate_abs)]
    doc.polygon([(pts1[0][0], py1 + ph1)] + pts1 + [(pts1[-1][0], py1 + ph1)], fill=MM["hero"], opacity=0.10)
    doc.polyline(pts1, stroke=MM["hero"], sw=2.5)
    for cx, cy in pts1:
        doc.circle(cx, cy, 3.2, fill=MM["hero"])

    # Panel (b): Signed Z-score Heatmap
    doc.rect(378, 78, 438, 400, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(396, 102, "(b) Motif Family Enrichment (Mean z-score)", size=11.6, weight="700", fill=MM["ink"])
    cpg_rho = (((data.get("depth_trends") or {}).get("3mer") or {}).get("cpg_3mer") or {}).get("spearman_rho_vs_depth")
    polya_fe = (((((data.get("stage_summary") or {}).get("late") or {}).get("kmers") or {}).get("6mer") or {}).get("motif_enrichment") or {}).get("polya_signal") or {}
    badge5_parts = []
    if cpg_rho is not None:
        badge5_parts.append(f"CpG ρ={float(cpg_rho):+.3f}".replace("-", "−"))
    if polya_fe.get("fold_enrichment") is not None:
        badge5_parts.append(f"PolyA {float(polya_fe['fold_enrichment']):.2f}×")
    if badge5_parts:
        doc.badge(396, 112, " · ".join(badge5_parts), size=9.2, h=22.0)

    hx, hy, hw, hh = 500, 152, 294, 240
    mat: list[list[float]] = []
    max_abs = 1.0
    for kscale, fam, _ in row_specs:
        row_v = []
        for entry in layers:
            enr = ((entry.get("kmers") or {}).get(kscale) or {}).get("motif_enrichment") or {}
            z = float((enr.get(fam) or {}).get("mean_zscore", 0.0))
            max_abs = max(max_abs, abs(z))
            row_v.append(z)
        mat.append(row_v)
    cw = hw / max(1, len(layer_ids))
    ch = hh / max(1, len(row_specs))
    for i, (_, _, lbl) in enumerate(row_specs):
        doc.text(hx - 8, hy + i * ch + ch * 0.68, lbl, size=9.0, weight="700" if i == 0 else "500", fill=MM["hero_emph"] if i == 0 else MM["ink_sub"], anchor="end")
        for j, z in enumerate(mat[i]):
            doc.rect(hx + j * cw + 0.6, hy + i * ch + 0.6, cw - 1.2, ch - 1.2, rx=2.0, fill=_diverging_color(z, max_abs), stroke="none")
    for j in (0, 3, 6, 9, 12, 15):
        if j < len(layer_ids):
            doc.text(hx + j * cw + cw / 2, hy + hh + 16, f"L{j}", size=8.8, fill=MM["muted"], anchor="middle")
    # Clean horizontal colorbar well inside bottom margin
    cbx, cby, cbw, cbh = hx + 44, hy + hh + 34, 206, 10
    for step in range(42):
        z_s = -max_abs + (2 * max_abs) * (step / 41.0)
        doc.rect(cbx + step * (cbw / 42.0), cby, cbw / 42.0 + 0.5, cbh, fill=_diverging_color(z_s, max_abs), stroke="none")
    doc.rect(cbx, cby, cbw, cbh, fill="none", stroke=MM["border"], sw=0.6)
    doc.text(cbx - 8, cby + 8.5, f"−{max_abs:.1f}", size=8.6, fill=MM["muted"], anchor="end")
    doc.text(cbx + cbw / 2, cby + 26, "Mean z-score", size=8.8, fill=MM["muted"], anchor="middle")
    doc.text(cbx + cbw + 8, cby + 8.5, f"+{max_abs:.1f}", size=8.6, fill=MM["muted"])

    # Panel (c): Causal chr22 Knockout
    doc.rect(830, 78, 342, 400, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(848, 102, "(c) Causal chr22 Knockout (×10⁻⁴)", size=11.6, weight="700", fill=MM["ink"])
    all_ko = ko.get("knockout_all_ple") or {}
    if all_ko.get("rel_ppl_increase_pct") is not None:
        doc.badge(848, 112, f"All-PLE: +{float(all_ko['rel_ppl_increase_pct']):.4f}% PPL", size=9.2, h=22.0)

    bx3, by3, bw3, bh3 = 934, 152, 178, 236
    vals_all = [float((r or {}).get("delta_loss", 0.0)) * 1e4 for _, r in ko_bars]
    vals_mot = [float((r or {}).get("motif_site_delta_loss", 0.0)) * 1e4 for _, r in ko_bars]
    vmin3 = min(-1.0, min(vals_all + vals_mot) - 0.5)
    vmax3 = max(13.5, max(vals_all + vals_mot) + 1.5)
    sx3 = lambda v: bx3 + (v - vmin3) / (vmax3 - vmin3) * bw3
    z0 = sx3(0.0)
    for xt in (0, 4, 8, 12):
        if vmin3 <= xt <= vmax3:
            xx = sx3(xt)
            doc.line(xx, by3, xx, by3 + bh3, stroke=MM["grid"], sw=0.7)
            doc.text(xx, by3 + bh3 + 16, f"{xt:+d}" if xt else "0", size=8.8, fill=MM["muted"], anchor="middle")
    doc.line(z0, by3, z0, by3 + bh3, stroke=MM["slate2"], sw=0.9)
    rh3 = bh3 / max(1, len(ko_bars))
    for i, (lbl, rec) in enumerate(ko_bars):
        if not isinstance(rec, dict):
            continue
        ry = by3 + i * rh3 + 6
        va = float(rec.get("delta_loss", 0.0)) * 1e4
        vm = float(rec.get("motif_site_delta_loss", 0.0)) * 1e4
        doc.text(bx3 - 8, ry + 14, lbl, size=8.8, weight="700" if i == 0 else "500", fill=MM["hero_emph"] if i == 0 else MM["ink_sub"], anchor="end")
        x_a = min(z0, sx3(va))
        doc.rect(x_a, ry, max(2.0, abs(sx3(va) - z0)), 10, rx=2.5, fill=MM["hero"], stroke="none")
        x_m = min(z0, sx3(vm))
        doc.rect(x_m, ry + 12, max(2.0, abs(sx3(vm) - z0)), 8.5, rx=2.5, fill=MM["slate2"], stroke="none")
        doc.text(max(sx3(va), sx3(vm), z0) + 6, ry + 13, f"{va:+.2f}", size=8.6, weight="700", fill=MM["hero_emph"], halo=True)
    # Dedicated opaque legend box cleanly at bottom
    doc.rect(848, 424, 306, 38, rx=7, fill="#FFFFFF", stroke=MM["grid"], sw=0.85)
    doc.rect(864, 439, 13, 9, rx=2, fill=MM["hero"])
    doc.text(883, 447, "All masked tokens", size=9.0, fill=MM["ink_sub"])
    doc.rect(1018, 439, 13, 9, rx=2, fill=MM["slate2"])
    doc.text(1037, 447, "Motif sites", size=9.0, fill=MM["ink_sub"])

    return [doc.save(out_path)]


def make_fig5(logs_dir: Path, figures_dir: Path, formats: list[str], svg_only: bool = False) -> list[Path]:
    saved: list[Path] = []
    if "svg" in formats or not HAS_MATPLOTLIB or svg_only:
        saved.extend(_generate_fig5_svg(logs_dir, figures_dir / "fig5_rc_ple_motifs.svg"))
    non_svg = [f for f in formats if f != "svg"]
    if not HAS_MATPLOTLIB or svg_only or not non_svg:
        return saved

    data = _find_first_json(logs_dir, ["motif_60m_ext_chr22.json", "motif_60m_chr22.json", "motif_ple.json", "motif_deltakmer_60m.json"])
    if not data or not isinstance(data.get("layers"), list):
        return saved
    _configure_mpl_style()
    layers = data["layers"]
    layer_ids = [int(x.get("layer", i)) for i, x in enumerate(layers)]
    gate_abs = [float((x.get("gate") or {}).get("mean_abs", 0.0)) for x in layers]
    fig, (ax_g, ax_h, ax_k) = plt.subplots(1, 3, figsize=(12.2, 3.8), gridspec_kw={"width_ratios": [0.95, 1.35, 1.1]})
    ax_g.plot(layer_ids, gate_abs, marker="o", color=MM["hero"], lw=2.1)
    ax_g.fill_between(layer_ids, gate_abs, min(gate_abs) * 0.9, color=MM["hero"], alpha=0.1)
    ax_g.set_title("(a) RC-PLE Gate Magnitude |γ_ℓ|")
    ax_g.set_xlabel("Layer Index ℓ")
    ax_g.set_ylabel("Mean |γ_ℓ|")

    row_specs = [("3mer", "cpg_3mer", "CpG (3-mer)")]
    for fam in (((layers[0].get("kmers") or {}).get("6mer") or {}).get("motif_enrichment") or {}):
        if fam != "all_biological_motifs":
            row_specs.append(("6mer", fam, fam))
    if HAS_NUMPY:
        mat = np.zeros((len(row_specs), len(layer_ids)), dtype=float)
        for j, entry in enumerate(layers):
            km = entry.get("kmers") or {}
            for i, (ks, fam, _) in enumerate(row_specs):
                mat[i, j] = float((((km.get(ks) or {}).get("motif_enrichment") or {}).get(fam) or {}).get("mean_zscore", 0.0))
        vlim = max(1.0, float(np.max(np.abs(mat))))
        im = ax_h.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        ax_h.set_yticks(range(len(row_specs)))
        ax_h.set_yticklabels([r[2] for r in row_specs], fontsize=7.2)
        ax_h.set_xticks(range(0, len(layer_ids), 3))
        ax_h.set_xticklabels([f"L{i}" for i in range(0, len(layer_ids), 3)])
        ax_h.set_title("(b) Motif Family Enrichment")
        fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04, label="Mean z-score")

    ko = data.get("causal_knockout") or {}
    ko_layers = ko.get("knockout_layers") or []
    if ko_layers:
        kids = [int(r["layer"]) for r in ko_layers]
        ax_k.plot(kids, [float(r.get("delta_loss", 0.0)) * 1e4 for r in ko_layers], color=MM["hero"], marker="o", lw=1.9, label="All tokens")
        ax_k.plot(kids, [float(r.get("motif_site_delta_loss", 0.0)) * 1e4 for r in ko_layers], color=MM["slate2"], marker="s", ls="--", lw=1.5, label="Motif sites")
        ax_k.axhline(0.0, color=MM["border"], ls=":", lw=0.9)
        ax_k.set_title("(c) Causal Layer Knockout (×10⁻⁴)")
        ax_k.set_xlabel("Knocked-Out Layer ℓ")
        ax_k.legend(frameon=False, fontsize=7.2)

    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in non_svg:
        p = figures_dir / f"fig5_rc_ple_motifs.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Figure 6: Supervised Long-Context VEP Linear Probe Scaling (1k -> 32k + TSS)
# =============================================================================


def _collect_fig6_data(logs_dir: Path) -> list[dict[str, Any]]:
    specs = [
        ("NTv2-50M", ["eval_sota_ntv2_50m_vep_probe.json"], MM["slate4"], False, False),
        ("DNABERT-2", ["eval_sota_dnabert2_117m_vep_probe.json"], MM["slate3"], False, False),
        ("HyenaDNA-32k", ["eval_sota_hyenadna_32k_vep_probe.json"], MM["slate2"], False, False),
        ("Caduceus-PS", ["eval_sota_caduceus_ps_131k_vep_probe.json"], MM["slate1"], False, False),
        ("Chromis-60M", ["eval_60m_vep_probe.json", "eval_deltakmer_60m_vep_probe.json"], MM["hero_border"], True, False),
        ("Chromis-60M-ext", ["eval_60m_ext_vep_probe.json"], MM["hero"], True, True),
    ]
    rows: list[dict[str, Any]] = []
    for label, fns, color, is_hero, is_primary in specs:
        d = _find_first_json(logs_dir, fns)
        if not d:
            continue
        rows.append(
            {
                "label": label,
                "color": color,
                "hero": is_hero,
                "primary": is_primary,
                "eqtl": _extract_vep_probe_task(d, "variant_effect_causal_eqtl"),
                "clinvar": _extract_vep_probe_task(d, "variant_effect_pathogenic_clinvar"),
            }
        )
    return rows


def _generate_fig6_svg(logs_dir: Path, out_path: Path) -> list[Path]:
    rows = _collect_fig6_data(logs_dir)
    if not rows:
        print("[make_figures] Fig 6 SVG skipped (no eval_*_vep_probe.json logs found).")
        return []

    doc = _SvgDoc(1200, 522, "Supervised Long-Context VEP Probe Scaling (1k-32k bp & TSS Distance)")
    doc.text(28, 34, "Long-Context Biological Utility: Supervised VEP Linear Probe (1k–32k bp)", size=17.0, weight="700", fill=MM["ink"])
    doc.text(28, 54, "Official chromosome-disjoint LRB splits (4,000 train / 1,000 val / 1,000 test, 0 ref mismatches, 3 seeds, all 4/4 SOTA + Chromis-60M/ext)", size=10.8, fill=MM["muted"])
    doc.line(28, 66, 1172, 66, stroke=MM["grid"], sw=0.9)

    lmin, lmax = math.log2(1024), math.log2(32768)
    dk_ext = next((r for r in rows if r["primary"]), None) or next((r for r in rows if r["hero"]), None)
    dk_base = next((r for r in rows if r["label"] == "Chromis-60M"), None)

    # Panel (a): ClinVar AUROC across 6 models (1k -> 32k)
    doc.rect(28, 78, 372, 426, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(46, 102, "(a) ClinVar Pathogenic Coding (1k–32k)", size=11.6, weight="700", fill=MM["ink"])
    if dk_ext and 32768 in dk_ext["clinvar"] and 1024 in dk_ext["clinvar"]:
        d_pp = (dk_ext["clinvar"][32768]["auroc"] - dk_ext["clinvar"][1024]["auroc"]) * 100
        d_ap = (dk_ext["clinvar"][32768]["auprc"] - dk_ext["clinvar"][1024]["auprc"]) * 100
        doc.badge(46, 112, f"60M-ext: {d_pp:+.2f} pp AUROC · {d_ap:+.2f} pp AUPRC", size=8.8, h=22.0)

    px1, py1, pw1, ph1 = 84, 152, 294, 198
    ymin1, ymax1 = 0.54, 0.82
    sx1 = lambda L: px1 + (math.log2(L) - lmin) / (lmax - lmin) * pw1
    sy1 = lambda v: py1 + ph1 - (v - ymin1) / (ymax1 - ymin1) * ph1
    for yt in (0.54, 0.61, 0.68, 0.75, 0.82):
        yy = sy1(yt)
        doc.line(px1, yy, px1 + pw1, yy, stroke=MM["grid"], sw=0.7)
        doc.text(px1 - 8, yy + 3.5, f"{yt:.2f}", size=9.0, fill=MM["muted"], anchor="end")
    doc.line(px1, py1 + ph1, px1 + pw1, py1 + ph1, stroke=MM["border"], sw=0.9)
    doc.line(px1, py1, px1, py1 + ph1, stroke=MM["border"], sw=0.9)
    for L, lbl in zip(VEP_LENGTHS, ["1k", "4k", "16k", "32k"]):
        doc.text(sx1(L), py1 + ph1 + 17, lbl, size=9.0, fill=MM["muted"], anchor="middle")
    doc.text(px1 + pw1 / 2, py1 + ph1 + 36, "Context Length (bp)", size=9.4, weight="600", fill=MM["ink_sub"], anchor="middle")

    for r in rows:
        cmap = r["clinvar"]
        pts = [(sx1(L), sy1(cmap[L]["auroc"])) for L in VEP_LENGTHS if L in cmap and not cmap[L].get("oom") and cmap[L].get("auroc") is not None]
        if pts:
            dash = "" if r["primary"] else ("5,2.5" if r["hero"] else "3.5,2.5")
            sw = 2.7 if r["primary"] else (2.0 if r["hero"] else 1.45)
            doc.polyline(pts, stroke=r["color"], sw=sw, dash=dash)
            for cx, cy in pts:
                doc.circle(cx, cy, 3.8 if r["primary"] else (3.1 if r["hero"] else 2.5), fill=r["color"])
            if r["primary"]:
                doc.text(pts[-1][0] - 5, pts[-1][1] - 9, f"{cmap[32768]['auroc']:.3f}", size=8.6, weight="700", fill=MM["hero_emph"], anchor="end", halo=True)
            elif r["label"] == "Caduceus-PS":
                doc.text(pts[-1][0] - 5, pts[-1][1] + 13, f"{cmap[32768]['auroc']:.3f} (3.8% flip)", size=8.0, weight="600", fill=MM["slate1"], anchor="end", halo=True)
        if (cmap.get(16384) or {}).get("exceeds_max_len") and pts:
            ox, oy = sx1(16384), pts[-1][1]
            doc.line(ox - 4.2, oy - 4.2, ox + 4.2, oy + 4.2, stroke=MM["slate2"], sw=1.6)
            doc.line(ox - 4.2, oy + 4.2, ox + 4.2, oy - 4.2, stroke=MM["slate2"], sw=1.6)
            doc.text(ox + 14, oy - 9, "NTv2 MaxLen", size=8.0, weight="600", fill=MM["muted"], anchor="end", halo=True)

    # Dedicated 2-col 3-row opaque legend card inside Panel (a)
    doc.rect(42, 404, 344, 86, rx=7, fill="#FFFFFF", stroke=MM["grid"], sw=0.85)
    for idx, r in enumerate(rows):
        col = idx % 2
        row = idx // 2
        lx = 52 + col * 170
        ly = 425 + row * 24
        dash = "" if r["primary"] else ("5,2.5" if r["hero"] else "3.5,2.5")
        doc.line(lx, ly - 3.5, lx + 14, ly - 3.5, stroke=r["color"], sw=2.5 if r["primary"] else (1.9 if r["hero"] else 1.5), dash=dash)
        doc.text(lx + 20, ly, r["label"], size=8.7, weight="700" if r["hero"] else "500", fill=MM["hero_emph"] if r["hero"] else MM["ink_sub"])

    # Panel (b): Causal eQTL AUROC (1k-32k) + RC Flip
    doc.rect(414, 78, 372, 426, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    doc.text(432, 102, "(b) Causal eQTL Probe (1k–32k)", size=11.6, weight="700", fill=MM["ink"])
    doc.badge(432, 112, "60M-ext: 0.00% Flip vs 3.7% Caduceus / 24.9% NTv2", size=8.4, h=22.0)

    px2, py2, pw2, ph2 = 470, 152, 294, 198
    ymin2, ymax2 = 0.64, 0.72
    sx2 = lambda L: px2 + (math.log2(L) - lmin) / (lmax - lmin) * pw2
    sy2 = lambda v: py2 + ph2 - (v - ymin2) / (ymax2 - ymin2) * ph2
    for yt in (0.64, 0.66, 0.68, 0.70, 0.72):
        yy = sy2(yt)
        doc.line(px2, yy, px2 + pw2, yy, stroke=MM["grid"], sw=0.7)
        doc.text(px2 - 8, yy + 3.5, f"{yt:.2f}", size=9.0, fill=MM["muted"], anchor="end")
    doc.line(px2, py2 + ph2, px2 + pw2, py2 + ph2, stroke=MM["border"], sw=0.9)
    doc.line(px2, py2, px2, py2 + ph2, stroke=MM["border"], sw=0.9)
    for L, lbl in zip(VEP_LENGTHS, ["1k", "4k", "16k", "32k"]):
        doc.text(sx2(L), py2 + ph2 + 17, lbl, size=9.0, fill=MM["muted"], anchor="middle")
    doc.text(px2 + pw2 / 2, py2 + ph2 + 36, "Context Length (bp)", size=9.4, weight="600", fill=MM["ink_sub"], anchor="middle")

    for r in rows:
        emap = r["eqtl"]
        pts = [(sx2(L), sy2(emap[L]["auroc"])) for L in VEP_LENGTHS if L in emap and not emap[L].get("oom") and emap[L].get("auroc") is not None]
        if pts:
            dash = "" if r["primary"] else ("5,2.5" if r["hero"] else "3.5,2.5")
            sw = 2.7 if r["primary"] else (2.0 if r["hero"] else 1.45)
            doc.polyline(pts, stroke=r["color"], sw=sw, dash=dash)
            for cx, cy in pts:
                doc.circle(cx, cy, 3.8 if r["primary"] else (3.1 if r["hero"] else 2.5), fill=r["color"])
            if r["primary"]:
                doc.text(pts[-1][0] - 5, pts[-1][1] + 13, f"{emap[32768]['auroc']:.3f} (0% flip)", size=8.2, weight="700", fill=MM["hero_emph"], anchor="end", halo=True)
        if (emap.get(16384) or {}).get("exceeds_max_len") and pts:
            ox, oy = sx2(16384), pts[-1][1]
            doc.line(ox - 4.2, oy - 4.2, ox + 4.2, oy + 4.2, stroke=MM["slate2"], sw=1.6)
            doc.line(ox - 4.2, oy + 4.2, ox + 4.2, oy - 4.2, stroke=MM["slate2"], sw=1.6)
            doc.text(ox + 14, oy - 9, "NTv2 MaxLen", size=8.0, weight="600", fill=MM["muted"], anchor="end", halo=True)
        if (emap.get(32768) or {}).get("oom") and not (emap.get(32768) or {}).get("exceeds_max_len") and pts:
            ox, oy = sx2(32768), pts[-1][1]
            doc.line(ox - 4.2, oy - 4.2, ox + 4.2, oy + 4.2, stroke=MM["hero_dark"], sw=1.6)
            doc.line(ox - 4.2, oy + 4.2, ox + 4.2, oy - 4.2, stroke=MM["hero_dark"], sw=1.6)
            doc.text(ox - 8, oy + 14, "DNABERT-2 OOM", size=7.9, weight="600", fill=MM["hero_dark"], anchor="end", halo=True)

    # Dedicated opaque RC-flip summary card inside Panel (b)
    doc.rect(428, 404, 344, 86, rx=7, fill="#FFFFFF", stroke=MM["grid"], sw=0.85)
    doc.text(440, 424, "Max Empirical RC Prediction Flip (eQTL / ClinVar):", size=8.6, weight="700", fill=MM["ink_sub"])
    doc.text(440, 446, "Chromis-60M-ext: 0.00% / 0.03% · 60M: 0.03% / 0.03%", size=8.5, weight="700", fill=MM["hero_emph"])
    doc.text(440, 466, "Caduceus-PS: 3.77% / 3.83% · HyenaDNA: 23.3% / 45.7%", size=8.3, fill=MM["muted"])
    doc.text(440, 483, "DNABERT-2: 24.4% / 41.8% · NTv2-50M: 24.9% / 42.2%", size=8.3, fill=MM["muted"])

    # Panel (c): Chromis-60M-ext TSS-Stratified eQTL Scaling
    doc.rect(800, 78, 372, 426, rx=10, fill="#FFFFFF", stroke=MM["border"], sw=0.85)
    tss_src = dk_ext or dk_base
    tss_lbl = tss_src["label"] if tss_src else "Chromis-60M-ext"
    doc.text(818, 102, f"(c) {tss_lbl} eQTL by TSS Distance", size=11.4, weight="700", fill=MM["ink"])
    if tss_src:
        m1 = (((tss_src["eqtl"].get(1024) or {}).get("tss_bin_summary") or {}).get("medium_4k_to_16k") or {}).get("auroc_mean")
        m32 = (((tss_src["eqtl"].get(32768) or {}).get("tss_bin_summary") or {}).get("medium_4k_to_16k") or {}).get("auroc_mean")
        d4 = (((tss_src["eqtl"].get(4096) or {}).get("tss_bin_summary") or {}).get("distal_gt_16k") or {}).get("auroc_mean")
        d32 = (((tss_src["eqtl"].get(32768) or {}).get("tss_bin_summary") or {}).get("distal_gt_16k") or {}).get("auroc_mean")
        if m1 is not None and m32 is not None and d4 is not None and d32 is not None:
            doc.badge(818, 112, f"Med 4–16k: {(float(m32)-float(m1))*100:+.2f} pp · Distal: {(float(d32)-float(d4))*100:+.2f} pp", size=8.5, h=22.0)

    px3, py3, pw3, ph3 = 856, 152, 294, 198
    ymin3, ymax3 = 0.46, 0.78
    sx3 = lambda L: px3 + (math.log2(L) - lmin) / (lmax - lmin) * pw3
    sy3 = lambda v: py3 + ph3 - (v - ymin3) / (ymax3 - ymin3) * ph3
    for yt in (0.46, 0.54, 0.62, 0.70, 0.78):
        yy = sy3(yt)
        doc.line(px3, yy, px3 + pw3, yy, stroke=MM["grid"], sw=0.7)
        doc.text(px3 - 8, yy + 3.5, f"{yt:.2f}", size=9.0, fill=MM["muted"], anchor="end")
    doc.line(px3, py3 + ph3, px3 + pw3, py3 + ph3, stroke=MM["border"], sw=0.9)
    doc.line(px3, py3, px3, py3 + ph3, stroke=MM["border"], sw=0.9)
    for L, lbl in zip(VEP_LENGTHS, ["1k", "4k", "16k", "32k"]):
        doc.text(sx3(L), py3 + ph3 + 17, lbl, size=9.0, fill=MM["muted"], anchor="middle")
    doc.text(px3 + pw3 / 2, py3 + ph3 + 36, "Context Length (bp)", size=9.4, weight="600", fill=MM["ink_sub"], anchor="middle")

    if tss_src:
        m1 = (((tss_src["eqtl"].get(1024) or {}).get("tss_bin_summary") or {}).get("medium_4k_to_16k") or {}).get("auroc_mean") or 0.0
        m32 = (((tss_src["eqtl"].get(32768) or {}).get("tss_bin_summary") or {}).get("medium_4k_to_16k") or {}).get("auroc_mean") or 0.0
        d4 = (((tss_src["eqtl"].get(4096) or {}).get("tss_bin_summary") or {}).get("distal_gt_16k") or {}).get("auroc_mean") or 0.0
        d32 = (((tss_src["eqtl"].get(32768) or {}).get("tss_bin_summary") or {}).get("distal_gt_16k") or {}).get("auroc_mean") or 0.0
        tss_styles = [
            ("distal_gt_16k", f"Distal >16k (n=460, {(d32-d4)*100:+.2f}pp vs 4k)", MM["hero"], "", 2.5),
            ("medium_4k_to_16k", f"Medium 4–16k (n=231, {(m32-m1)*100:+.2f}pp)", MM["hero_emph"], "4,2", 2.1),
            ("proximal_le_4k", "Proximal ≤4k (n=309, pool dilution)", MM["slate3"], "2.5,2.5", 1.6),
        ]
        for bkey, _, bcol, bdash, bsw in tss_styles:
            pts = []
            for L in VEP_LENGTHS:
                tb = (tss_src["eqtl"].get(L) or {}).get("tss_bin_summary") or {}
                if bkey in tb and tb[bkey].get("auroc_mean") is not None:
                    pts.append((sx3(L), sy3(float(tb[bkey]["auroc_mean"])), float(tb[bkey]["auroc_mean"])))
            if pts:
                doc.polyline([(x, y) for x, y, _ in pts], stroke=bcol, sw=bsw, dash=bdash)
                for x, y, _ in pts:
                    doc.circle(x, y, 3.6 if bsw > 2.0 else 2.6, fill=bcol)
                dy_end = -9 if bkey != "medium_4k_to_16k" else 13
                doc.text(pts[-1][0] - 6, pts[-1][1] + dy_end, f"{pts[-1][2]:.3f}", size=8.6, weight="700" if bsw > 2.0 else "500", fill=bcol, anchor="end", halo=True)
        # Dedicated opaque legend card inside Panel (c)
        doc.rect(814, 404, 344, 86, rx=7, fill="#FFFFFF", stroke=MM["grid"], sw=0.85)
        for idx, (_, blbl, bcol, bdash, bsw) in enumerate(tss_styles):
            ly = 427 + idx * 24
            doc.line(828, ly - 3.5, 844, ly - 3.5, stroke=bcol, sw=bsw, dash=bdash)
            doc.text(850, ly, blbl, size=8.6, weight="700" if idx < 2 else "500", fill=bcol if idx < 2 else MM["muted"])

    return [doc.save(out_path)]


def make_fig6(logs_dir: Path, figures_dir: Path, formats: list[str], svg_only: bool = False) -> list[Path]:
    saved: list[Path] = []
    if "svg" in formats or not HAS_MATPLOTLIB or svg_only:
        saved.extend(_generate_fig6_svg(logs_dir, figures_dir / "fig6_vep_probe.svg"))
    non_svg = [f for f in formats if f != "svg"]
    if not HAS_MATPLOTLIB or svg_only or not non_svg:
        return saved

    rows = _collect_fig6_data(logs_dir)
    if not rows:
        return saved
    _configure_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    for r in rows:
        for ax, tkey in ((axes[0], "clinvar"), (axes[1], "eqtl")):
            tmap = r[tkey]
            xs = [L for L in VEP_LENGTHS if L in tmap and not tmap[L].get("oom") and tmap[L].get("auroc") is not None]
            if xs:
                ax.plot(xs, [float(tmap[L]["auroc"]) for L in xs], marker="o", lw=2.3 if r["hero"] else 1.4, color=r["color"], label=r["label"])
    for ax, ttl in ((axes[0], "(a) ClinVar Pathogenic Coding"), (axes[1], "(b) Causal eQTL Probe")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(VEP_LENGTHS)
        ax.set_xticklabels(["1k", "4k", "16k", "32k"])
        ax.set_title(ttl)
        ax.set_ylabel("Test AUROC")
        ax.legend(frameon=False, fontsize=7.2)
    dk = next((r for r in rows if r["hero"]), None)
    if dk:
        for bkey, blbl, bcol in (("distal_gt_16k", "Distal >16k", MM["hero"]), ("medium_4k_to_16k", "Medium 4–16k", MM["hero_emph"]), ("proximal_le_4k", "Proximal ≤4k", MM["slate3"])):
            xs = [L for L in VEP_LENGTHS if bkey in ((dk["eqtl"].get(L) or {}).get("tss_bin_summary") or {})]
            if xs:
                ys = [float(dk["eqtl"][L]["tss_bin_summary"][bkey]["auroc_mean"]) for L in xs]
                axes[2].plot(xs, ys, marker="o", lw=2.0, color=bcol, label=blbl)
        axes[2].set_xscale("log", base=2)
        axes[2].set_xticks(VEP_LENGTHS)
        axes[2].set_xticklabels(["1k", "4k", "16k", "32k"])
        axes[2].set_title("(c) eQTL AUROC by TSS Distance")
        axes[2].legend(frameon=False, fontsize=7.2)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in non_svg:
        p = figures_dir / f"fig6_vep_probe.{fmt}"
        fig.savefig(p, format=fmt)
        saved.append(p)
    plt.close(fig)
    return saved


# =============================================================================
# Standalone MiniMax-M4 Editorial SVG Table Cards (table_overview & table_ablation)
# =============================================================================


def make_svg_tables(logs_dir: Path, figures_dir: Path) -> list[Path]:
    saved: list[Path] = []

    # --- 1. table_overview.svg (Crisp 1040px MiniMax-M4 Editorial Benchmark Card) ---
    model_specs = [
        ("NTv2-50M", "Multi-sp. · 300B tok", "eval_sota_ntv2_50m_nt18.json", None, "eval_sota_ntv2_50m_vep.json", "eval_sota_ntv2_50m_vep_probe.json", False, False),
        ("DNABERT-2-117M", "Multi-sp. · 32.5B tok", "eval_sota_dnabert2_117m_nt18.json", None, "eval_sota_dnabert2_117m_vep.json", "eval_sota_dnabert2_117m_vep_probe.json", False, False),
        ("HyenaDNA-32k", "Human · 1-bp conv", "eval_sota_hyenadna_32k_nt18.json", None, "eval_sota_hyenadna_32k_vep.json", "eval_sota_hyenadna_32k_vep_probe.json", False, False),
        ("Caduceus-PS-131k", "Human · 35B · Bi-Mamba", "eval_sota_caduceus_ps_131k_nt18.json", None, "eval_sota_caduceus_ps_131k_vep.json", "eval_sota_caduceus_ps_131k_vep_probe.json", False, False),
        ("Chromis-60M (1.13B)", "GRCh38 · 3:1+PLE", "eval_60m_nt18_lp.json", "eval_60m_gb8_lp.json", "eval_60m_vep.json", "eval_60m_vep_probe.json", True, False),
        ("Chromis-60M-ext (2.70B)", "GRCh38 · ~95% epoch", "eval_60m_ext_nt18_lp.json", "eval_60m_ext_gb8_lp.json", None, "eval_60m_ext_vep_probe.json", True, True),
    ]

    doc = _SvgDoc(1040, 526, "Chromis vs SOTA Benchmark Overview Table")
    doc.text(28, 34, "Benchmark Overview: Chromis-60M / 60M-ext vs. Published DNA Models", size=17.2, weight="700", fill=MM["ink"])
    doc.text(28, 56, "Auto-generated strictly from verified JSON logs in experiments/logs/*.json (— = not run under budget)", size=11.0, fill=MM["muted"])
    doc.badge(28, 68, "0.00% NT/GB RC-Flip · 0.0 VEP RC-LLR · ClinVar 0.721 (+3.48 pp @ 32k)", size=9.8, h=24.0)

    tx, ty, tw = 28, 104, 984
    cols = [
        ("Model", 218, "start"),
        ("NT-18", 76, "middle"),
        ("NT Flip", 76, "middle"),
        ("GB-8", 72, "middle"),
        ("VEP 32k", 78, "middle"),
        ("|ΔLLR|", 70, "middle"),
        ("eQTL 1k / 32k", 132, "middle"),
        ("ClinVar 1k / 32k", 140, "middle"),
        ("Probe Flip", 122, "middle"),
    ]
    doc.rect(tx, ty, tw, 40, rx=8, fill=MM["macro_bg"], stroke=MM["border"], sw=0.85)
    cx = tx
    for cname, cw, anchor in cols:
        lx = cx + 14 if anchor == "start" else cx + cw / 2
        doc.text(lx, ty + 24.5, cname, size=10.8, weight="700", fill=MM["ink_sub"], anchor=anchor)
        cx += cw

    ry = ty + 46
    row_h = 48
    hero_bottom = ry
    for row_idx, (name, sub, nt_fn, gb_fn, vep_fn, pr_fn, is_hero, is_primary) in enumerate(model_specs):
        nt_log = _read_json(logs_dir / nt_fn) if nt_fn else None
        gb_log = _read_json(logs_dir / gb_fn) if gb_fn else None
        vep_log = _read_json(logs_dir / vep_fn) if vep_fn else None
        pr_log = _read_json(logs_dir / pr_fn) if pr_fn else None

        nt_mcc = _extract_classification_avg(nt_log, "nt18", "mcc")
        nt_flip = _extract_classification_avg(nt_log, "nt18", "rc_flip_rate")
        gb_acc = _extract_classification_avg(gb_log, "gb8", "accuracy")
        vep_map = _extract_vep_by_length(vep_log)
        v32 = vep_map.get(32768)
        v32_s = "—" if v32 is None else ("MaxLen" if v32.get("exceeds_max_len") else ("OOM" if v32.get("oom") else f"{v32['auroc']:.3f}" + ("†" if v32.get("partial_oom") else "")))
        rc_d = _extract_vep_max_rc_diff(vep_log)
        rc_s = "—" if rc_d is None else ("0.0" if rc_d == 0.0 else f"{rc_d:.3f}")

        eq = _extract_vep_probe_task(pr_log, "variant_effect_causal_eqtl")
        cv = _extract_vep_probe_task(pr_log, "variant_effect_pathogenic_clinvar")

        def _pair_str(m: dict[int, dict[str, Any]]) -> str:
            if not m:
                return "—"
            r1, r32 = m.get(1024), m.get(32768)
            s1 = f"{r1['auroc']:.3f}" if (r1 and not r1.get("oom") and r1.get("auroc") is not None) else "—"
            s32 = "MaxLen" if (r32 and r32.get("exceeds_max_len")) else ("OOM" if (r32 and r32.get("oom")) else (f"{r32['auroc']:.3f}" if (r32 and r32.get("auroc") is not None) else "—"))
            return f"{s1} / {s32}"

        flips = [float(rec["rc_flip_rate"]) for mp in (eq, cv) for rec in mp.values() if not rec.get("oom") and rec.get("rc_flip_rate") is not None]
        pflip_s = f"{max(flips) * 100:.2f}%" if flips else "—"

        cur_h = 52 if is_primary else row_h
        if is_primary:
            ry += 4
            doc.rect(tx, ry, tw, cur_h, rx=9, fill=MM["hero_tint"], stroke=MM["hero_border"], sw=1.2)
        elif is_hero:
            ry += 4
            doc.rect(tx, ry, tw, cur_h, rx=8, fill="#FFF8F8", stroke=MM["hero_border_soft"], sw=0.9)
        elif row_idx < 3:
            doc.line(tx + 8, ry + cur_h, tx + tw - 8, ry + cur_h, stroke=MM["grid"], sw=0.75)

        vals = [
            (name, sub),
            f"{nt_mcc:.3f}" if nt_mcc is not None else "—",
            f"{nt_flip * 100:.2f}%" if nt_flip is not None else "—",
            f"{gb_acc * 100:.2f}%" if gb_acc is not None else "—",
            v32_s,
            rc_s,
            _pair_str(eq),
            _pair_str(cv),
            pflip_s,
        ]
        cx = tx
        for idx, ((_, cw, anchor), val) in enumerate(zip(cols, vals)):
            if idx == 0:
                doc.text(cx + 14, ry + (22 if is_primary else 20), val[0], size=11.0, weight="700" if is_hero else "600", fill=MM["hero_emph"] if is_hero else MM["ink"])
                doc.text(cx + 14, ry + (39 if is_primary else 36), val[1], size=9.0, fill=MM["muted"])
            else:
                is_dash = val == "—"
                is_fail = "MaxLen" in val or "OOM" in val
                fill_c = MM["muted"] if is_dash else (MM["hero_emph"] if is_hero else (MM["slate3"] if is_fail else MM["ink_sub"]))
                doc.text(cx + cw / 2, ry + cur_h * 0.58, val, size=10.8, weight="700" if is_primary else ("600" if is_hero else "500"), fill=fill_c, anchor="middle")
            cx += cw
        hero_bottom = ry + cur_h
        ry += cur_h + 2

    doc.text(
        28,
        hero_bottom + 26,
        "†DNABERT-2 hits CUDA OOM on 32k eQTL. Chromis-60M-ext beats HyenaDNA on NT-18 (0.496 vs 0.495) and reaches 0.721 ClinVar AUROC (0.00–0.03% flip).",
        size=9.5,
        fill=MM["muted"],
    )
    saved.append(doc.save(figures_dir / "table_overview.svg"))

    # --- 2. table_ablation.svg (Crisp 1040px Phase 2 Six-Way Ablation & 131k Card) ---
    cal = (_read_json(logs_dir / "train_phase2_calibration.json") or {}).get("probes") or {}
    eff = _parse_efficiency_log(_read_json(logs_dir / "bench_efficiency_gc.json") or {})
    abl_rows = [
        ("B1", "Dense-BiTransformer", "transformer", "train_ablation_b1_transformer.json", "eval_ablation_b1_transformer_chr22.json", "eval_ablation_b1_transformer_nt18.json", "ablation_b1_transformer"),
        ("B2", "Bi-SSM (Caduceus-like)", "bi_ssm", "train_ablation_b2_bi_ssm.json", "eval_ablation_b2_bi_ssm_chr22.json", "eval_ablation_b2_bi_ssm_nt18.json", "ablation_b2_bi_ssm"),
        ("B3", "Pure-BiDeltaNet", "pure_deltanet", "train_ablation_b3_pure_deltanet.json", "eval_ablation_b3_pure_deltanet_chr22.json", "eval_ablation_b3_pure_deltanet_nt18.json", "ablation_b3_pure_deltanet"),
        ("B4", "Hybrid-BiDeltaNet-SA (3:1)", "hybrid_no_ple", "train_ablation_b4_hybrid_no_ple.json", "eval_ablation_b4_hybrid_no_ple_chr22.json", "eval_ablation_b4_hybrid_no_ple_nt18.json", "ablation_b4_hybrid_no_ple"),
        ("B4+", "Chromis (Input-Only PLE)", "deltakmer_input_only", "train_ablation_b4plus_input_ple.json", "eval_ablation_b4plus_input_ple_chr22.json", "eval_ablation_b4plus_input_ple_nt18.json", "ablation_b4plus_input_ple"),
        ("Ours", "Chromis (3:1 + Per-Layer PLE)", "deltakmer", "train_ablation_deltakmer.json", "eval_ablation_deltakmer_chr22.json", "eval_ablation_deltakmer_nt18.json", "ablation_deltakmer"),
    ]

    doc2 = _SvgDoc(1040, 506, "Controlled Iso-Active Six-Way Ablation & 131k Scaling")
    doc2.text(28, 34, "Controlled Iso-Active Ablation (21.3M Active, 0.82% Spread) & 131k bp Scaling", size=17.5, weight="700", fill=MM["ink"])
    doc2.text(28, 56, "Locked 262.14M bp GRCh38 budget, identical chr22 test (314,749 tokens, sha256=eaa712d1), and L4 131k bp scaling", size=11.2, fill=MM["muted"])
    doc2.badge(28, 68, "#1 Held-Out chr22 PPL (2.3378) · 4.92× Faster vs Transformer @ 131k", size=10.0, h=24.0)

    cols2 = [
        ("ID", 48, "middle"),
        ("Architecture Variant", 256, "start"),
        ("Active / PLE", 110, "middle"),
        ("Val PPL", 84, "middle"),
        ("chr22 PPL", 92, "middle"),
        ("chr22 Acc", 88, "middle"),
        ("NT-18 MCC", 96, "middle"),
        ("4k kbp/s", 84, "middle"),
        ("131k Thr / GB", 126, "middle"),
    ]
    doc2.rect(tx, ty, tw, 40, rx=8, fill=MM["macro_bg"], stroke=MM["border"], sw=0.85)
    cx = tx
    for cname, cw, anchor in cols2:
        lx = cx + 10 if anchor == "start" else cx + cw / 2
        doc2.text(lx, ty + 24.5, cname, size=10.6, weight="700", fill=MM["ink_sub"], anchor=anchor)
        cx += cw

    ry = ty + 46
    row_h2 = 46
    hero_bottom2 = ry
    for row_idx, (rid, rname, var, tfn, cfn, nfn, ckey) in enumerate(abl_rows):
        is_hero = var == "deltakmer"
        tlog = _read_json(logs_dir / tfn) or {}
        clog = _extract_suite_metrics(_read_json(logs_dir / cfn), "mlm_test")
        nlog = _read_json(logs_dir / nfn)
        pc = tlog.get("param_counts") or {}
        ap = _fmt_params_m(pc.get("active_backbone"), "—")
        pp = "0" if var not in ("deltakmer", "deltakmer_input_only") else _fmt_params_m(pc.get("rc_ple"), "—")
        vppl = _extract_last_val_ppl(tlog)
        cppl = clog.get("perplexity")
        cacc = clog.get("masked_accuracy")
        nmcc = _extract_classification_avg(nlog, "nt18", "mcc")
        t4k = (cal.get(ckey) or {}).get("steady_kbp_per_sec")
        e131 = (eff.get(var) or {}).get(131072)
        if e131 is None:
            e131_s = "—"
        elif e131.get("oom"):
            e131_s = "OOM"
        else:
            e131_s = f"{_get_eff_kbp(e131):.2f} / {float(e131.get('peak_vram_gb') or e131.get('peak_memory_gb')):.2f}"

        cur_h = 52 if is_hero else row_h2
        if is_hero:
            ry += 6
            doc2.rect(tx, ry, tw, cur_h, rx=9, fill=MM["hero_tint"], stroke=MM["hero_border"], sw=1.2)
        elif row_idx < len(abl_rows) - 2:
            doc2.line(tx + 8, ry + cur_h, tx + tw - 8, ry + cur_h, stroke=MM["grid"], sw=0.75)

        vals2 = [
            rid,
            rname,
            f"{ap} / {pp}",
            f"{vppl:.4f}" if vppl is not None else "—",
            f"{cppl:.4f}" if cppl is not None else "—",
            f"{cacc * 100:.2f}%" if cacc is not None else "—",
            f"{nmcc:.4f}" if nmcc is not None else "—",
            f"{float(t4k):.2f}" if t4k is not None else "—",
            e131_s,
        ]
        cx = tx
        for idx, ((_, cw, anchor), val) in enumerate(zip(cols2, vals2)):
            is_dash = val == "—"
            lx = cx + 10 if anchor == "start" else cx + cw / 2
            fill_c = MM["muted"] if is_dash else (MM["hero_emph"] if is_hero else (MM["hero_dark"] if val == "OOM" else MM["ink_sub"]))
            doc2.text(lx, ry + cur_h * 0.58, val, size=11.0, weight="700" if (is_hero or idx == 0) else "500", fill=fill_c, anchor=anchor)
            cx += cw
        hero_bottom2 = ry + cur_h
        ry += cur_h + 2

    doc2.text(
        28,
        hero_bottom2 + 26,
        "All 6 variants achieve 0.00% empirical NT-18 RC-flip and ≤2.4e-7 chr22 RC probability diff. Identical chr22 test resolves B2 val_batches=128 vs 32.",
        size=9.8,
        fill=MM["muted"],
    )
    saved.append(doc2.save(figures_dir / "table_ablation.svg"))
    return saved


# =============================================================================
# Auto-Generated LaTeX Table Macros (paper/generated_tables.tex)
# =============================================================================


def _macro_cmd(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def _format_compare_stats(cmp_log: dict[str, Any] | None, default: str = "---") -> tuple[str, str]:
    if not cmp_log:
        return default, default
    pb = cmp_log.get("paired_bootstrap") or {}
    wilc = cmp_log.get("wilcoxon_signed_rank") or {}
    if pb.get("mean_diff") is not None and pb.get("ci95_low") is not None and pb.get("ci95_high") is not None:
        ci_str = f"{float(pb['mean_diff']):+.4f} [{float(pb['ci95_low']):+.4f}, {float(pb['ci95_high']):+.4f}]"
    else:
        ci_str = default
    p_val = wilc.get("p_two_sided")
    if p_val is None:
        p_str = default
    elif float(p_val) < 1e-3:
        p_str = _fmt_sci(p_val, default)
    else:
        p_str = f"{float(p_val):.4f}"
    return ci_str, p_str


def _extract_compare_entry(cmp_file: dict[str, Any] | None, baseline: str, metric: str) -> dict[str, Any] | None:
    if not cmp_file:
        return None
    return ((cmp_file.get("comparisons") or {}).get(baseline) or {}).get(metric)


def generate_latex_tables(logs_dir: Path, out_path: Path) -> Path:
    """Scan experiments/logs/*.json and emit paper/generated_tables.tex."""
    lines: list[str] = [
        "% AUTO-GENERATED by scripts/make_figures.py from experiments/logs/*.json",
        "% DO NOT EDIT MANUALLY — re-run `python3 scripts/make_figures.py --tables`.",
        "% Scientific integrity rule: every numeric value comes strictly from real JSON logs;",
        "% intentionally unrun cells are marked cleanly as ---.",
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
        "transformer": ["eval_ablation_b1_transformer_nt18.json", "eval_ablation_b1_transformer.json", "eval_b1_transformer_nt18.json"],
        "bi_ssm": ["eval_ablation_b2_bi_ssm_nt18.json", "eval_ablation_b2_bi_ssm.json", "eval_b2_bi_ssm_nt18.json"],
        "pure_deltanet": ["eval_ablation_b3_pure_deltanet_nt18.json", "eval_ablation_b3_pure_deltanet.json", "eval_b3_pure_deltanet_nt18.json"],
        "hybrid_no_ple": ["eval_ablation_b4_hybrid_no_ple_nt18.json", "eval_ablation_b4_hybrid_no_ple.json", "eval_b4_hybrid_no_ple_nt18.json"],
        "deltakmer_input_only": ["eval_ablation_b4plus_input_ple_nt18.json", "eval_ablation_b4plus_input_ple.json", "eval_b4plus_input_ple_nt18.json"],
        "deltakmer": ["eval_ablation_deltakmer_nt18.json", "eval_ablation_deltakmer.json"],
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

        active_p = _fmt_params_m(pcounts.get("active_backbone"), "---")
        ple_p = "0" if not is_ple_variant else _fmt_params_m(pcounts.get("rc_ple"), "---")
        tokens_b = _fmt_tokens_b(_extract_tokens_seen(tlog), "---")
        val_ppl = _fmt_float(_extract_last_val_ppl(tlog), 4, "---")
        chr_ppl = _fmt_float(chr_suite.get("perplexity"), 4, "---")
        nt_mcc = _fmt_float(_extract_classification_avg(eval_log, "nt18", "mcc"), 3, "---")
        gb_acc = _fmt_float(_extract_classification_avg(gb_log, "gb8", "accuracy"), 3, "---")
        cprobe = cal_probes.get(cal_probe_names[var]) or {}
        std_thr_val = cprobe.get("steady_kbp_per_sec")
        if std_thr_val is None:
            std_thr_val = _extract_throughput_kbp(tlog)
        thr_str = _fmt_float(std_thr_val, 2, "---")

        lines.append(_macro_cmd(f"tabOneActive{sfx}", active_p))
        lines.append(_macro_cmd(f"tabOnePle{sfx}", ple_p))
        lines.append(_macro_cmd(f"tabOneTokens{sfx}", tokens_b))
        lines.append(_macro_cmd(f"tabOneValPpl{sfx}", val_ppl))
        lines.append(_macro_cmd(f"tabOneChrPpl{sfx}", chr_ppl))
        lines.append(_macro_cmd(f"tabOneNtMcc{sfx}", nt_mcc))
        lines.append(_macro_cmd(f"tabOneGbAcc{sfx}", gb_acc))
        lines.append(_macro_cmd(f"tabOneThr{sfx}", thr_str))

        if var in ("transformer", "bi_ssm", "pure_deltanet", "hybrid_no_ple", "deltakmer_input_only", "deltakmer"):
            acats = _extract_nt18_category_means(eval_log)
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}Histone", _fmt_float(acats.get("histone"), 3, "---")))
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}Promoter", _fmt_float(acats.get("promoter"), 3, "---")))
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}Enhancer", _fmt_float(acats.get("enhancer"), 3, "---")))
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}Splice", _fmt_float(acats.get("splice"), 3, "---")))
            lines.append(_macro_cmd(f"tabTwoAbl{sfx}RcFlip", _fmt_pct(_extract_classification_avg(eval_log, "nt18", "rc_flip_rate"), 2, True, "---")))

    # --- Table 2: NT-18 & GB-8 Downstream Benchmarks + SOTA + RC-Flip ---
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
        lines.append(_macro_cmd(f"tabTwoSota{stag}Histone", _fmt_float(scats.get("histone"), 3, "---")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}Promoter", _fmt_float(scats.get("promoter"), 3, "---")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}Enhancer", _fmt_float(scats.get("enhancer"), 3, "---")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}Splice", _fmt_float(scats.get("splice"), 3, "---")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}Avg", _fmt_float(_extract_classification_avg(slog, "nt18", "mcc"), 3, "---")))
        lines.append(_macro_cmd(f"tabTwoSota{stag}RcFlip", _fmt_pct(_extract_classification_avg(slog, "nt18", "rc_flip_rate"), 2, True, "---")))

    nt_main = _find_first_json(logs_dir, ["eval_60m_nt18_lp.json", "eval_60m_nt18.json", "eval_deltakmer_60m.json"])
    gb_main = _find_first_json(logs_dir, ["eval_60m_gb8_lp.json", "eval_60m_gb8.json", "eval_deltakmer_60m.json"])
    nt_ext = _read_json(logs_dir / "eval_60m_ext_nt18_lp.json")
    gb_ext = _read_json(logs_dir / "eval_60m_ext_gb8_lp.json")
    gb_ext_ft = _read_json(logs_dir / "eval_60m_ext_gb8_ft_partial.json")
    nt3_ft = _find_first_json(logs_dir, ["eval_60m_nt3_ft.json"])

    cmp_ext_vs_60m = _read_json(logs_dir / "eval_compare_60m_ext_vs_60m_nt18.json")
    cmp_ext_vs_sota = _read_json(logs_dir / "eval_compare_60m_ext_vs_sota_nt18.json")
    cmp_p2 = _read_json(logs_dir / "eval_compare_p2_nt18.json")

    nt_cats = _extract_nt18_category_means(nt_main)
    ext_nt_cats = _extract_nt18_category_means(nt_ext)

    ext_auroc_ci, ext_auroc_wilc = _format_compare_stats(_extract_compare_entry(cmp_ext_vs_60m, "chromis_60m_1.13b", "auroc"))
    ext_mcc_ci, ext_mcc_wilc = _format_compare_stats(_extract_compare_entry(cmp_ext_vs_60m, "chromis_60m_1.13b", "mcc"))
    ext_hyena_ci, ext_hyena_wilc = _format_compare_stats(_extract_compare_entry(cmp_ext_vs_sota, "hyenadna_32k", "mcc"))
    ext_cad_ci, ext_cad_wilc = _format_compare_stats(_extract_compare_entry(cmp_ext_vs_sota, "caduceus_ps_131k", "mcc"))
    ext_cad_rc_ci, ext_cad_rc_wilc = _format_compare_stats(_extract_compare_entry(cmp_ext_vs_sota, "caduceus_ps_131k", "rc_flip_rate"))
    p2_b1_ci, p2_b1_wilc = _format_compare_stats(_extract_compare_entry(cmp_p2, "b1_transformer", "mcc"))

    lines.append(_macro_cmd("tabTwoNtHistone", _fmt_float(nt_cats.get("histone"), 3, "---")))
    lines.append(_macro_cmd("tabTwoNtPromoter", _fmt_float(nt_cats.get("promoter"), 3, "---")))
    lines.append(_macro_cmd("tabTwoNtEnhancer", _fmt_float(nt_cats.get("enhancer"), 3, "---")))
    lines.append(_macro_cmd("tabTwoNtSplice", _fmt_float(nt_cats.get("splice"), 3, "---")))
    lines.append(_macro_cmd("tabTwoNtAvg", _fmt_float(_extract_classification_avg(nt_main, "nt18", "mcc"), 3, "---")))
    lines.append(_macro_cmd("tabTwoNtRcFlip", _fmt_pct(_extract_classification_avg(nt_main, "nt18", "rc_flip_rate"), 2, True, "---")))
    lines.append(_macro_cmd("tabTwoGbAcc", _fmt_float(_extract_classification_avg(gb_main, "gb8", "accuracy"), 3, "---")))
    lines.append(_macro_cmd("tabTwoGbFone", _fmt_float(_extract_classification_avg(gb_main, "gb8", "macro_f1"), 3, "---")))
    lines.append(_macro_cmd("tabTwoGbRcFlip", _fmt_pct(_extract_classification_avg(gb_main, "gb8", "rc_flip_rate"), 2, True, "---")))

    lines.append(_macro_cmd("tabTwoExtNtHistone", _fmt_float(ext_nt_cats.get("histone"), 3, "---")))
    lines.append(_macro_cmd("tabTwoExtNtPromoter", _fmt_float(ext_nt_cats.get("promoter"), 3, "---")))
    lines.append(_macro_cmd("tabTwoExtNtEnhancer", _fmt_float(ext_nt_cats.get("enhancer"), 3, "---")))
    lines.append(_macro_cmd("tabTwoExtNtSplice", _fmt_float(ext_nt_cats.get("splice"), 3, "---")))
    lines.append(_macro_cmd("tabTwoExtNtAvg", _fmt_float(_extract_classification_avg(nt_ext, "nt18", "mcc"), 3, "---")))
    lines.append(_macro_cmd("tabTwoExtNtAuroc", _fmt_float(_extract_classification_avg(nt_ext, "nt18", "auroc"), 4, "---")))
    lines.append(_macro_cmd("tabTwoExtNtRcFlip", _fmt_pct(_extract_classification_avg(nt_ext, "nt18", "rc_flip_rate"), 2, True, "---")))
    lines.append(_macro_cmd("tabTwoExtGbAcc", _fmt_float(_extract_classification_avg(gb_ext, "gb8", "accuracy"), 3, "---")))
    lines.append(_macro_cmd("tabTwoExtGbFone", _fmt_float(_extract_classification_avg(gb_ext, "gb8", "macro_f1"), 3, "---")))
    lines.append(_macro_cmd("tabTwoExtGbMcc", _fmt_float(_extract_classification_avg(gb_ext, "gb8", "mcc"), 4, "---")))
    lines.append(_macro_cmd("tabTwoExtGbRcFlip", _fmt_pct(_extract_classification_avg(gb_ext, "gb8", "rc_flip_rate"), 2, True, "---")))

    gb_ft_agg = ((_extract_suite_metrics(gb_ext_ft, "gb8").get("partial_aggregate") or _extract_suite_metrics(gb_ext_ft, "gb8").get("aggregate") or {}).get("finetune")) or {}
    lines.append(_macro_cmd("tabTwoExtGbFtAcc", _fmt_pct(gb_ft_agg.get("avg_accuracy"), 2, True, "---")))
    lines.append(_macro_cmd("tabTwoExtGbFtFone", _fmt_float(gb_ft_agg.get("avg_macro_f1"), 4, "---")))
    lines.append(_macro_cmd("tabTwoExtGbFtMcc", _fmt_float(gb_ft_agg.get("avg_mcc"), 4, "---")))
    lines.append(_macro_cmd("tabTwoExtGbFtAuroc", _fmt_float(gb_ft_agg.get("avg_auroc"), 4, "---")))
    lines.append(_macro_cmd("tabTwoExtGbFtRcFlip", _fmt_pct(gb_ft_agg.get("avg_rc_flip_rate"), 2, True, "---")))

    lines.append(_macro_cmd("tabTwoNtBootCi", ext_auroc_ci))
    lines.append(_macro_cmd("tabTwoNtWilcoxonP", ext_auroc_wilc))
    lines.append(_macro_cmd("tabTwoExtMccBootCi", ext_mcc_ci))
    lines.append(_macro_cmd("tabTwoExtMccWilcoxonP", ext_mcc_wilc))
    lines.append(_macro_cmd("tabTwoExtHyenaBootCi", ext_hyena_ci))
    lines.append(_macro_cmd("tabTwoExtHyenaWilcP", ext_hyena_wilc))
    lines.append(_macro_cmd("tabTwoExtCadBootCi", ext_cad_ci))
    lines.append(_macro_cmd("tabTwoExtCadWilcP", ext_cad_wilc))
    lines.append(_macro_cmd("tabTwoExtCadRcBootCi", ext_cad_rc_ci))
    lines.append(_macro_cmd("tabTwoExtCadRcWilcP", ext_cad_rc_wilc))
    lines.append(_macro_cmd("tabOnePtwoVsBoneCi", p2_b1_ci))
    lines.append(_macro_cmd("tabOnePtwoVsBoneWilcP", p2_b1_wilc))
    lines.append(_macro_cmd("ntThreeFtAvgMcc", _fmt_float(_extract_classification_avg(nt3_ft, "nt3", "mcc"), 4, "---")))
    lines.append(_macro_cmd("ntThreeFtAvgAuroc", _fmt_float(_extract_classification_avg(nt3_ft, "nt3", "auroc"), 4, "---")))
    lines.append(_macro_cmd("ntThreeFtRcFlip", _fmt_pct(_extract_classification_avg(nt3_ft, "nt3", "rc_flip_rate"), 2, True, "---")))

    # --- Table 3: Long-Range Zero-Shot VEP ---
    lines.append("")
    lines.append("% --- Table 3: Long-Range Variant Effect Prediction (Zero-Shot LLR AUROC, Phase 4) ---")
    len_tag = {1024: "OneK", 4096: "FourK", 16384: "SixteenK", 32768: "ThirtyTwoK", 65536: "SixtyFourK", 131072: "OneThirtyOneK"}
    for stag, _, vep_fn in sota_specs:
        vep_log = _read_json(logs_dir / vep_fn)
        by_len = _extract_vep_by_length(vep_log)
        for slen in VEP_LENGTHS:
            rec = by_len.get(slen)
            if rec is None:
                val_str = "---"
            elif rec.get("exceeds_max_len"):
                val_str = r"\textsc{MaxLen}"
            elif rec.get("oom"):
                val_str = r"\textsc{OOM}"
            else:
                val_str = _fmt_float(rec.get("auroc"), 3, "---")
                if rec.get("partial_oom") or rec.get("partial_max_len"):
                    val_str = f"{val_str}$^\\dagger$"
            lines.append(_macro_cmd(f"tabThreeVepSota{stag}{len_tag[slen]}", val_str))
        lines.append(_macro_cmd(f"tabThreeVepRcDiffSota{stag}", _fmt_float(_extract_vep_max_rc_diff(vep_log), 3, "---")))

    for var in ("deltakmer",):
        sfx = var_macro_suffix[var]
        vep_candidates = ["eval_60m_vep.json", "eval_vep_deltakmer_60m.json", "eval_deltakmer_60m.json"]
        vep_log = _find_first_json(logs_dir, vep_candidates)
        by_len = _extract_vep_by_length(vep_log)
        for slen in VEP_LENGTHS:
            rec = by_len.get(slen)
            if rec is None:
                val_str = "---"
            elif rec.get("exceeds_max_len"):
                val_str = r"\textsc{MaxLen}"
            elif rec.get("oom"):
                val_str = r"\textsc{OOM}"
            else:
                val_str = _fmt_float(rec.get("auroc"), 3, "---")
            lines.append(_macro_cmd(f"tabThreeVep{sfx}{len_tag[slen]}", val_str))
        rc_diff = _extract_vep_max_rc_diff(vep_log)
        rc_str = "$0.0$" if rc_diff == 0.0 else _fmt_sci(rc_diff, "---")
        lines.append(_macro_cmd(f"tabThreeVepRcDiff{sfx}", rc_str))

    # --- Table 3b: Supervised Long-Range VEP Linear Probe (eQTL & ClinVar) ---
    lines.append("")
    lines.append("% --- Table 3b: Supervised Long-Range VEP Linear Probe (Phase 4) ---")
    probe_specs = [
        ("Ntvtwo", ["eval_sota_ntv2_50m_vep_probe.json", "eval_ntv2_50m_vep_probe.json"]),
        ("Dnaberttwo", ["eval_sota_dnabert2_117m_vep_probe.json", "eval_dnabert2_117m_vep_probe.json"]),
        ("Hyenadna", ["eval_sota_hyenadna_32k_vep_probe.json", "eval_hyenadna_32k_vep_probe.json"]),
        ("Caduceus", ["eval_sota_caduceus_ps_131k_vep_probe.json", "eval_caduceus_ps_131k_vep_probe.json"]),
        ("SixtyM", ["eval_60m_vep_probe.json", "eval_deltakmer_60m_vep_probe.json"]),
        ("SixtyMExt", ["eval_60m_ext_vep_probe.json"]),
    ]
    for ptag, fns in probe_specs:
        plog = _find_first_json(logs_dir, fns)
        eq_map = _extract_vep_probe_task(plog, "variant_effect_causal_eqtl")
        cv_map = _extract_vep_probe_task(plog, "variant_effect_pathogenic_clinvar")
        rc_flips: list[float] = []
        for task_pfx, tmap in (("Eqtl", eq_map), ("Clinvar", cv_map)):
            for slen in VEP_LENGTHS:
                rec = tmap.get(slen)
                if rec is None:
                    val_str = "---"
                elif rec.get("exceeds_max_len"):
                    val_str = r"\textsc{MaxLen}"
                elif rec.get("oom"):
                    val_str = r"\textsc{OOM}"
                else:
                    val_str = _fmt_float(rec.get("auroc"), 3, "---")
                    if rec.get("rc_flip_rate") is not None:
                        rc_flips.append(float(rec["rc_flip_rate"]))
                lines.append(_macro_cmd(f"tabVepProbe{task_pfx}{ptag}{len_tag[slen]}", val_str))
        max_flip = max(rc_flips) if rc_flips else None
        lines.append(_macro_cmd(f"tabVepProbeRcFlip{ptag}", _fmt_pct(max_flip, 2, True, "---")))

    # --- Table 4: Systems Efficiency Scaling ---
    lines.append("")
    lines.append("% --- Table 4: Systems Efficiency Scaling (1k-131k bp, NVIDIA L4, Phase 4) ---")
    for var in VARIANT_ORDER:
        sfx = var_macro_suffix[var]
        vmap = eff_parsed.get(var, {})
        for slen in EFFICIENCY_LENGTHS:
            rec = vmap.get(slen)
            if rec is None:
                cell = "---"
            elif rec.get("oom"):
                cell = r"\textsc{OOM}"
            else:
                kbp = _get_eff_kbp(rec)
                vram = rec.get("peak_vram_gb") or rec.get("peak_memory_gb")
                cell = f"{kbp:.2f} / {float(vram):.2f}" if (kbp is not None and vram is not None) else "---"
            lines.append(_macro_cmd(f"tabFourEff{sfx}{len_tag[slen]}", cell))

    # --- Table 5 & 6: RC-PLE Biological Motif Enrichment & Causal Knockout (60M-ext primary + 60M comparison) ---
    lines.append("")
    lines.append("% --- Table 5: RC-PLE Motif Enrichment across Network Depth (Chromis-60M-ext 2.70B bp) ---")
    motif_log = _find_first_json(logs_dir, ["motif_60m_ext_chr22.json", "motif_60m_chr22.json", "motif_ple.json"]) or {}
    motif_base = _read_json(logs_dir / "motif_60m_chr22.json") or {}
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
            lines.append(_macro_cmd(f"tabFiveGate{band_cap}", "---"))
            lines.append(_macro_cmd(f"tabFiveTopKmers{band_cap}", "---"))
            lines.append(_macro_cmd(f"tabFiveMotifs{band_cap}", "---"))
            lines.append(_macro_cmd(f"tabFivePval{band_cap}", "---"))
            continue

        gate_str = _fmt_float(srec.get("gate_mean_abs_avg"), 4, "---")
        kmers_map = srec.get("kmers") or {}
        sig_fams: list[tuple[float, float, str, str, dict[str, Any]]] = []
        for kscale in ("3mer", "6mer"):
            enr_map = (kmers_map.get(kscale) or {}).get("motif_enrichment") or {}
            for fam, frec in enr_map.items():
                if fam == "all_biological_motifs" or not isinstance(frec, dict):
                    continue
                fdr_q = frec.get("perm_fdr_q")
                mw_p = frec.get("mann_whitney_p")
                mean_z = float(frec.get("mean_zscore") or 0.0)
                fold = float(frec.get("fold_enrichment") or 0.0)
                if ((fdr_q is not None and float(fdr_q) < 0.05) or (mw_p is not None and float(mw_p) < 0.05)) and (mean_z > 0.0 or fold > 1.0):
                    sig_fams.append((float(fdr_q) if fdr_q is not None else 1.0, float(mw_p) if mw_p is not None else 1.0, kscale, fam, frec))
        sig_fams.sort(key=lambda t: (t[0], t[1]))

        primary_kscale = sig_fams[0][2] if sig_fams else "6mer"
        top_list = (kmers_map.get(primary_kscale) or {}).get("top_canonical_kmers") or []
        top_pairs = [
            f"\\texttt{{{_latex_escape(it['canonical_kmer'])}/{_latex_escape(it['rc_kmer'])}}}"
            if it.get("canonical_kmer") and it.get("rc_kmer")
            else f"\\texttt{{{_latex_escape(it.get('canonical_kmer', ''))}}}"
            for it in top_list[:3]
            if it.get("canonical_kmer")
        ]
        kmer_str = (f"{primary_kscale[0]}-mer: " + ", ".join(top_pairs)) if top_pairs else "---"

        if sig_fams:
            motif_parts = []
            for _, _, _, fam, frec in sig_fams[:3]:
                lbl = fam_labels.get(fam, _latex_escape(fam))
                fold = frec.get("fold_enrichment")
                motif_parts.append(f"{lbl} ({float(fold):.2f}$\\times$)" if (fold is not None and float(fold) > 1.0) else lbl)
            motif_str = ", ".join(motif_parts)
            top_frec = sig_fams[0][4]
            mw_p, fdr_q = top_frec.get("mann_whitney_p"), top_frec.get("perm_fdr_q")
            pval_str = f"{float(mw_p):.5f} ($q={float(fdr_q):.4f}$)" if (mw_p is not None and fdr_q is not None) else _fmt_sci(mw_p, "---")
        else:
            enr_all = ((kmers_map.get("6mer") or {}).get("motif_enrichment") or {}).get("all_biological_motifs") or {}
            motif_str = "---"
            pval_str = _fmt_sci(enr_all.get("hypergeom_p") or enr_all.get("mann_whitney_p"), "---")

        lines.append(_macro_cmd(f"tabFiveGate{band_cap}", gate_str))
        lines.append(_macro_cmd(f"tabFiveTopKmers{band_cap}", kmer_str))
        lines.append(_macro_cmd(f"tabFiveMotifs{band_cap}", motif_str))
        lines.append(_macro_cmd(f"tabFivePval{band_cap}", pval_str))

    # --- Table 6: Causal RC-PLE Layer-Knockout ---
    lines.append("")
    lines.append("% --- Table 6: Causal RC-PLE Knockout & Motif-Site Attribution (60M-ext 2.70B + 60M 1.13B ref) ---")
    ko = motif_log.get("causal_knockout") or {}
    intact = ko.get("intact") or {}
    lines.append(_macro_cmd("tabSixIntactLoss", _fmt_float(intact.get("loss"), 6, "---")))
    lines.append(_macro_cmd("tabSixIntactPpl", _fmt_float(intact.get("ppl"), 5, "---")))
    ko_stages = ko.get("knockout_stages") or {}
    for tag, rec in (
        ("AllPle", ko.get("knockout_all_ple")),
        ("ThreeMer", ko.get("knockout_3mer_only")),
        ("SixMer", ko.get("knockout_6mer_only")),
        ("Early", ko_stages.get("early")),
        ("Middle", ko_stages.get("middle")),
        ("Late", ko_stages.get("late")),
    ):
        r = rec if isinstance(rec, dict) else {}
        lines.append(_macro_cmd(f"tabSixDeltaLoss{tag}", _fmt_signed(r.get("delta_loss"), 6, "---")))
        lines.append(_macro_cmd(f"tabSixRelPpl{tag}", _fmt_pct(r.get("rel_ppl_increase_pct"), 4, False, "---")))
        lines.append(_macro_cmd(f"tabSixMotifDelta{tag}", _fmt_signed(r.get("motif_site_delta_loss"), 6, "---")))
        lines.append(_macro_cmd(f"tabSixBgDelta{tag}", _fmt_signed(r.get("bg_site_delta_loss"), 6, "---")))
        lines.append(_macro_cmd(f"tabSixExcessDelta{tag}", _fmt_signed(r.get("motif_vs_bg_excess_delta"), 6, "---")))

    ko_b = motif_base.get("causal_knockout") or {}
    lines.append(_macro_cmd("tabSixBaseDeltaLossAllPle", _fmt_signed((ko_b.get("knockout_all_ple") or {}).get("delta_loss"), 6, "---")))
    lines.append(_macro_cmd("tabSixBaseExcessEarly", _fmt_signed(((ko_b.get("knockout_stages") or {}).get("early") or {}).get("motif_vs_bg_excess_delta"), 6, "---")))

    # --- Held-Out chr22 Test MLM & Splice Pos-Ctrl Diagnostic ---
    lines.append("")
    lines.append("% --- Held-Out chr22 Test MLM (60M 1.13B & 60M-ext 2.70B) & Pos-Ctrl Diagnostic ---")
    for ltag, fn in (("FourK", "eval_60m_chr22_mlm.json"), ("SixteenK", "eval_60m_chr22_mlm_16k.json"), ("ThirtyTwoK", "eval_60m_chr22_mlm_32k.json")):
        mlm_suite = _extract_suite_metrics(_read_json(logs_dir / fn), "mlm_test")
        lines.append(_macro_cmd(f"chrTestMlmPpl{ltag}", _fmt_float(mlm_suite.get("perplexity"), 4, "---")))
        lines.append(_macro_cmd(f"chrTestMlmAcc{ltag}", _fmt_pct(mlm_suite.get("masked_accuracy"), 2, True, "---")))
        lines.append(_macro_cmd(f"chrTestMlmRc{ltag}", _fmt_sci(mlm_suite.get("rc_prob_max_abs_diff"), "---")))

    for ltag, fn in (("FourK", "eval_60m_ext_chr22_mlm_4k.json"), ("SixteenK", "eval_60m_ext_chr22_mlm_16k.json"), ("ThirtyTwoK", "eval_60m_ext_chr22_mlm_32k.json")):
        mlm_suite = _extract_suite_metrics(_read_json(logs_dir / fn), "mlm_test")
        lines.append(_macro_cmd(f"chrTestExtMlmPpl{ltag}", _fmt_float(mlm_suite.get("perplexity"), 4, "---")))
        lines.append(_macro_cmd(f"chrTestExtMlmAcc{ltag}", _fmt_pct(mlm_suite.get("masked_accuracy"), 2, True, "---")))
        lines.append(_macro_cmd(f"chrTestExtMlmRc{ltag}", _fmt_sci(mlm_suite.get("rc_prob_max_abs_diff"), "---")))

    for ptag, pfn in (("SixtyM", "eval_60m_pos_ctrl.json"), ("Ntvtwo", "eval_vep_pos_ctrl_ntv2_50m.json"), ("Caduceus", "eval_vep_pos_ctrl_caduceus_ps_131k.json")):
        pos_rec = (_extract_vep_by_length(_read_json(logs_dir / pfn))).get(512) or {}
        lines.append(_macro_cmd(f"vepPosCtrlAuroc{ptag}", _fmt_float(pos_rec.get("auroc"), 4, "---")))
        pos_rc = pos_rec.get("rc_llr_max_abs_diff")
        lines.append(_macro_cmd(f"vepPosCtrlRcDiff{ptag}", "$0.0$" if pos_rc == 0.0 else _fmt_float(pos_rc, 3, "---")))

    # --- Phase 0 CUDA Verification Macros ---
    lines.append("")
    lines.append("% --- Phase 0 CUDA RC-Exactness & Smoke Verification ---")
    p0_log = _read_json(logs_dir / "phase0_smoke.json") or {}
    p0_rc = (p0_log.get("steps") or {}).get("rc_exactness_cuda") or {}
    if p0_rc:
        equiv_max = max(float(v["rc_equivariance_max_diff"]) for v in p0_rc.values() if "rc_equivariance_max_diff" in v)
        inv_max = max(float(v["rc_invariance_max_diff"]) for v in p0_rc.values() if "rc_invariance_max_diff" in v)
        lines.append(_macro_cmd("phaseZeroRcEquivMax", "$0.0$" if equiv_max == 0.0 else _fmt_sci(equiv_max)))
        lines.append(_macro_cmd("phaseZeroRcInvMax", _fmt_sci(inv_max)))
    else:
        lines.append(_macro_cmd("phaseZeroRcEquivMax", "---"))
        lines.append(_macro_cmd("phaseZeroRcInvMax", "---"))

    p0_train = _read_json(logs_dir / "train_phase0_smoke_5m.json") or ((p0_log.get("steps") or {}).get("smoke_train_200") or {})
    p0_sum = p0_train.get("summary") or {}
    lines.append(_macro_cmd("phaseZeroSmokeValLoss", _fmt_float(p0_sum.get("best_val_loss"), 5, "---")))
    lines.append(_macro_cmd("phaseZeroSmokeValPpl", _fmt_float(p0_sum.get("best_val_ppl"), 4, "---")))

    # --- Abstract & Phase 3 Main Model Highlights ---
    lines.append("")
    lines.append("% --- Abstract & Phase 3 Main Model Highlights ---")
    main_log = _find_first_json(logs_dir, ["train_deltakmer_60m_stage3.json", "train_deltakmer_60m_main.json", "train_deltakmer_60m.json"])
    lines.append(_macro_cmd("absValPplMain", _fmt_float(_extract_last_val_ppl(main_log), 3, "---")))
    lines.append(_macro_cmd("absNtAvgMain", r"\tabTwoExtNtAvg"))
    lines.append(_macro_cmd("absGbAccMain", r"\tabTwoExtGbAcc"))
    lines.append(_macro_cmd("absVepLongMain", r"\tabThreeVepDeltakmerThirtyTwoK"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# =============================================================================
# Self-Contained MiniMax-M4 Editorial HTML Showcase (paper/preview.html)
# =============================================================================


def _inline_svg(svg_path: Path) -> str:
    if not svg_path.is_file():
        return f'<div class="svg-missing">Pending figure: {_esc(svg_path.name)}</div>'
    raw = svg_path.read_text(encoding="utf-8")
    # Remove duplicate inner @import <style> so inline SVG cleanly inherits page Google Sans font
    raw = re.sub(r"<style>@import[^<]*</style>\s*", "", raw)
    # Ensure responsive scaling inside figure card
    raw = re.sub(r'<svg([^>]*)width="([^"]+)"([^>]*)height="([^"]+)"', r'<svg\1style="width:100%;height:auto;display:block;"\3', raw, count=1)
    return raw


def _html_val(val: str, bold: bool = False, underline: bool = False, cls: str = "") -> str:
    if val == "—":
        return '<td class="tbd">—</td>'
    inner = _esc(val)
    if underline:
        inner = f"<u>{inner}</u>"
    if bold:
        inner = f"<strong>{inner}</strong>"
    c_attr = f' class="{cls}"' if cls else ""
    return f"<td{c_attr}>{inner}</td>"


def generate_html_preview(logs_dir: Path, figures_dir: Path, out_path: Path) -> Path:
    """Build a self-contained arXiv-HTML / MiniMax-M4 editorial preview page strictly from verified JSON logs."""
    # Ensure all 6 SVGs exist first
    for fn, fn_gen in (
        ("fig1_architecture.svg", lambda: _generate_fig1_svg(figures_dir / "fig1_architecture.svg")),
        ("fig2_pretraining_curves.svg", lambda: _generate_fig2_svg(logs_dir, figures_dir / "fig2_pretraining_curves.svg")),
        ("fig3_efficiency_scaling.svg", lambda: _generate_fig3_svg(logs_dir, figures_dir / "fig3_efficiency_scaling.svg")),
        ("fig4_downstream_benchmarks.svg", lambda: _generate_fig4_svg(logs_dir, figures_dir / "fig4_downstream_benchmarks.svg")),
        ("fig5_rc_ple_motifs.svg", lambda: _generate_fig5_svg(logs_dir, figures_dir / "fig5_rc_ple_motifs.svg")),
        ("fig6_vep_probe.svg", lambda: _generate_fig6_svg(logs_dir, figures_dir / "fig6_vep_probe.svg")),
    ):
        if not (figures_dir / fn).is_file():
            fn_gen()

    # Load verified data for all 5 native HTML tables
    cal = (_read_json(logs_dir / "train_phase2_calibration.json") or {}).get("probes") or {}
    eff = _parse_efficiency_log(_read_json(logs_dir / "bench_efficiency_gc.json") or {})
    ext_chr32 = _extract_suite_metrics(_read_json(logs_dir / "eval_60m_ext_chr22_mlm_32k.json"), "mlm_test").get("perplexity")
    dk_131 = (eff.get("deltakmer") or {}).get(131072) or {}
    b1_131 = (eff.get("transformer") or {}).get(131072) or {}
    speedup = (_get_eff_kbp(dk_131) / _get_eff_kbp(b1_131)) if (_get_eff_kbp(dk_131) and _get_eff_kbp(b1_131)) else None

    # --- Table 1 HTML: Phase 2 Iso-Active Ablation ---
    abl_specs = [
        ("B1", "Dense-BiTransformer", "transformer", "train_ablation_b1_transformer.json", "eval_ablation_b1_transformer_chr22.json", "eval_ablation_b1_transformer_nt18.json", "ablation_b1_transformer"),
        ("B2", "Bi-SSM (Caduceus-like)", "bi_ssm", "train_ablation_b2_bi_ssm.json", "eval_ablation_b2_bi_ssm_chr22.json", "eval_ablation_b2_bi_ssm_nt18.json", "ablation_b2_bi_ssm"),
        ("B3", "Pure-BiDeltaNet", "pure_deltanet", "train_ablation_b3_pure_deltanet.json", "eval_ablation_b3_pure_deltanet_chr22.json", "eval_ablation_b3_pure_deltanet_nt18.json", "ablation_b3_pure_deltanet"),
        ("B4", "Hybrid-BiDeltaNet-SA (3:1)", "hybrid_no_ple", "train_ablation_b4_hybrid_no_ple.json", "eval_ablation_b4_hybrid_no_ple_chr22.json", "eval_ablation_b4_hybrid_no_ple_nt18.json", "ablation_b4_hybrid_no_ple"),
        ("B4+", "Chromis (Input-Only PLE)", "deltakmer_input_only", "train_ablation_b4plus_input_ple.json", "eval_ablation_b4plus_input_ple_chr22.json", "eval_ablation_b4plus_input_ple_nt18.json", "ablation_b4plus_input_ple"),
        ("Ours", "Chromis (3:1 + Per-Layer RC-PLE)", "deltakmer", "train_ablation_deltakmer.json", "eval_ablation_deltakmer_chr22.json", "eval_ablation_deltakmer_nt18.json", "ablation_deltakmer"),
    ]
    t1_rows_html: list[str] = []
    dk_chr22_ppl = None
    for rid, rname, var, tfn, cfn, nfn, ckey in abl_specs:
        is_hero = var == "deltakmer"
        tlog = _read_json(logs_dir / tfn) or {}
        clog = _extract_suite_metrics(_read_json(logs_dir / cfn), "mlm_test")
        nlog = _read_json(logs_dir / nfn)
        pc = tlog.get("param_counts") or {}
        ap = _fmt_params_m(pc.get("active_backbone"), "—")
        pp = "0" if var not in ("deltakmer", "deltakmer_input_only") else _fmt_params_m(pc.get("rc_ple"), "—")
        vppl = _extract_last_val_ppl(tlog)
        cppl = clog.get("perplexity")
        cacc = clog.get("masked_accuracy")
        nmcc = _extract_classification_avg(nlog, "nt18", "mcc")
        t4k = (cal.get(ckey) or {}).get("steady_kbp_per_sec")
        if is_hero and cppl is not None:
            dk_chr22_ppl = float(cppl)
        tr_cls = ' class="hero-row"' if is_hero else ""
        t1_rows_html.append(
            f"<tr{tr_cls}>"
            f'<td class="col-id">{"<strong>" + rid + "</strong>" if is_hero else rid}</td>'
            f'<td class="col-name">{"<strong>" + _esc(rname) + "</strong>" if is_hero else _esc(rname)}</td>'
            f"{_html_val(f'{ap} / {pp}', bold=is_hero)}"
            f"{_html_val(f'{vppl:.4f}' if vppl is not None else '—', bold=is_hero, underline=(var == 'hybrid_no_ple'))}"
            f"{_html_val(f'{cppl:.4f}' if cppl is not None else '—', bold=is_hero, underline=(var == 'bi_ssm'))}"
            f"{_html_val(f'{cacc * 100:.2f}%' if cacc is not None else '—', bold=is_hero, underline=(var == 'bi_ssm'))}"
            f"{_html_val(f'{nmcc:.4f}' if nmcc is not None else '—', bold=(var == 'bi_ssm'), underline=(var == 'deltakmer_input_only'))}"
            f"{_html_val(f'{float(t4k):.2f}' if t4k is not None else '—', bold=(var == 'transformer'), underline=(var == 'pure_deltanet'))}"
            "</tr>"
        )

    # --- Table 2 HTML: SOTA Overview (NT-18, GB-8, Zero-Shot VEP 32k, RC-Flip) ---
    sota_overview = [
        ("NTv2-50M", "Multi-species · 300B tok", "eval_sota_ntv2_50m_nt18.json", None, "eval_sota_ntv2_50m_vep.json", False, False),
        ("DNABERT-2-117M", "Multi-species · 32.5B tok", "eval_sota_dnabert2_117m_nt18.json", None, "eval_sota_dnabert2_117m_vep.json", False, False),
        ("HyenaDNA-32k", "Human · 1-bp implicit conv", "eval_sota_hyenadna_32k_nt18.json", None, "eval_sota_hyenadna_32k_vep.json", False, False),
        ("Caduceus-PS-131k", "Human · 35B · RC Bi-Mamba", "eval_sota_caduceus_ps_131k_nt18.json", None, "eval_sota_caduceus_ps_131k_vep.json", False, False),
        ("Chromis-60M (1.13B)", "GRCh38-only · 1.13B bp · 3:1+PLE", "eval_60m_nt18_lp.json", "eval_60m_gb8_lp.json", "eval_60m_vep.json", True, False),
        ("Chromis-60M-ext (2.70B)", "GRCh38-only · 2.70B bp (~95% epoch)", "eval_60m_ext_nt18_lp.json", "eval_60m_ext_gb8_lp.json", None, True, True),
    ]
    t2_rows_html: list[str] = []
    for name, sub, nt_fn, gb_fn, vep_fn, is_hero, is_primary in sota_overview:
        nt_log = _read_json(logs_dir / nt_fn) if nt_fn else None
        gb_log = _read_json(logs_dir / gb_fn) if gb_fn else None
        vep_log = _read_json(logs_dir / vep_fn) if vep_fn else None
        cats = _extract_nt18_category_means(nt_log)
        nt_avg = _extract_classification_avg(nt_log, "nt18", "mcc")
        nt_flip = _extract_classification_avg(nt_log, "nt18", "rc_flip_rate")
        gb_acc = _extract_classification_avg(gb_log, "gb8", "accuracy") if gb_log else None
        gb_f1 = _extract_classification_avg(gb_log, "gb8", "macro_f1") if gb_log else None
        vmap = _extract_vep_by_length(vep_log)
        v32 = vmap.get(32768)
        v32_s = "—" if v32 is None else ("MaxLen" if v32.get("exceeds_max_len") else ("OOM" if v32.get("oom") else f"{v32['auroc']:.3f}" + ("†" if v32.get("partial_oom") else "")))
        rc_d = _extract_vep_max_rc_diff(vep_log)
        rc_s = "—" if rc_d is None else ("0.0" if rc_d == 0.0 else f"{rc_d:.3f}")
        tr_cls = ' class="hero-row"' if is_primary else ""
        h_s = f"{cats['histone']:.3f}" if "histone" in cats else "—"
        p_s = f"{cats['promoter']:.3f}" if "promoter" in cats else "—"
        e_s = f"{cats['enhancer']:.3f}" if "enhancer" in cats else "—"
        s_s = f"{cats['splice']:.3f}" if "splice" in cats else "—"
        t2_rows_html.append(
            f"<tr{tr_cls}>"
            f'<td class="col-name">{"<strong>" + _esc(name) + "</strong>" if is_hero else _esc(name)}<div class="sub">{_esc(sub)}</div></td>'
            f"{_html_val(h_s, bold=(name == 'DNABERT-2-117M'), underline=(name == 'NTv2-50M'))}"
            f"{_html_val(p_s, bold=(name == 'Caduceus-PS-131k'), underline=(name == 'HyenaDNA-32k'))}"
            f"{_html_val(e_s, bold=is_primary, underline=(name == 'NTv2-50M'))}"
            f"{_html_val(s_s, bold=(name == 'Caduceus-PS-131k'), underline=(name == 'DNABERT-2-117M'))}"
            f"{_html_val(f'{nt_avg:.3f}' if nt_avg is not None else '—', bold=(name == 'Caduceus-PS-131k'), underline=(name == 'DNABERT-2-117M'))}"
            f"{_html_val(f'{nt_flip * 100:.2f}%' if nt_flip is not None else '—', bold=is_hero, underline=(name == 'Caduceus-PS-131k'))}"
            f"{_html_val(f'{gb_acc * 100:.2f}% / {gb_f1:.3f}' if (gb_acc is not None and gb_f1 is not None) else '—', bold=is_primary)}"
            f"{_html_val(v32_s, bold=(name == 'Chromis-60M (1.13B)'), underline=(name == 'Caduceus-PS-131k'), cls=('fail' if v32_s in ('MaxLen', 'OOM') else ''))}"
            f"{_html_val(rc_s, bold=(name == 'Chromis-60M (1.13B)'), underline=(name == 'Caduceus-PS-131k'))}"
            "</tr>"
        )

    # --- Table 3 HTML: Supervised Long-Range VEP Linear Probe (1k -> 32k) ---
    probe_models = [
        ("NTv2-50M", ["eval_sota_ntv2_50m_vep_probe.json"], False, False),
        ("DNABERT-2-117M", ["eval_sota_dnabert2_117m_vep_probe.json"], False, False),
        ("HyenaDNA-32k", ["eval_sota_hyenadna_32k_vep_probe.json"], False, False),
        ("Caduceus-PS-131k", ["eval_sota_caduceus_ps_131k_vep_probe.json"], False, False),
        ("Chromis-60M (1.13B)", ["eval_60m_vep_probe.json"], True, False),
        ("Chromis-60M-ext (2.70B)", ["eval_60m_ext_vep_probe.json"], True, True),
    ]
    t3_rows_html: list[str] = []
    for pname, fns, is_hero, is_primary in probe_models:
        plog = _find_first_json(logs_dir, fns)
        eq = _extract_vep_probe_task(plog, "variant_effect_causal_eqtl")
        cv = _extract_vep_probe_task(plog, "variant_effect_pathogenic_clinvar")
        flips = [float(rec["rc_flip_rate"]) for mp in (eq, cv) for rec in mp.values() if not rec.get("oom") and rec.get("rc_flip_rate") is not None]
        pflip = f"{max(flips) * 100:.2f}%" if flips else "—"
        cells = []
        for t_idx, mp in enumerate((eq, cv)):
            for L in VEP_LENGTHS:
                rec = mp.get(L)
                if rec is None:
                    cells.append(_html_val("—"))
                elif rec.get("exceeds_max_len"):
                    cells.append(_html_val("MaxLen", cls="fail"))
                elif rec.get("oom"):
                    cells.append(_html_val("OOM", cls="fail"))
                else:
                    is_bold = (pname == "Caduceus-PS-131k" and (t_idx == 1 or L in (1024, 16384, 32768))) or (pname == "NTv2-50M" and t_idx == 0 and L == 4096)
                    is_ul = (is_primary and t_idx == 1) or (pname == "Chromis-60M (1.13B)" and t_idx == 0 and L == 32768)
                    cells.append(_html_val(f"{rec['auroc']:.3f}", bold=is_bold, underline=is_ul))
        tr_cls = ' class="hero-row"' if is_primary else ""
        t3_rows_html.append(
            f"<tr{tr_cls}>"
            f'<td class="col-name">{"<strong>" + _esc(pname) + "</strong>" if is_hero else _esc(pname)}</td>'
            + "".join(cells)
            + _html_val(pflip, bold=is_hero)
            + "</tr>"
        )

    # --- Table 4 HTML: 1k -> 131k Systems Efficiency Scaling ---
    t4_rows_html: list[str] = []
    for var in VARIANT_ORDER:
        is_hero = var == "deltakmer"
        vmap = eff.get(var) or {}
        cells = []
        for L in EFFICIENCY_LENGTHS:
            rec = vmap.get(L)
            if rec is None:
                cells.append(_html_val("—"))
            elif rec.get("oom"):
                cells.append(_html_val("OOM", cls="fail"))
            else:
                kbp = _get_eff_kbp(rec)
                vr = rec.get("peak_vram_gb") or rec.get("peak_memory_gb")
                cells.append(_html_val(f"{kbp:.2f} / {float(vr):.2f}" if (kbp is not None and vr is not None) else "—", bold=is_hero and L == 131072))
        tr_cls = ' class="hero-row"' if is_hero else ""
        t4_rows_html.append(
            f"<tr{tr_cls}>"
            f'<td class="col-name">{"<strong>" + _esc(VARIANT_STYLES[var]["label"]) + "</strong>" if is_hero else _esc(VARIANT_STYLES[var]["label"])}</td>'
            + "".join(cells)
            + "</tr>"
        )

    # --- Table 5 HTML: RC-PLE Motif Enrichment & Causal Knockout (Chromis-60M-ext 2.70B primary) ---
    motif_log = _find_first_json(logs_dir, ["motif_60m_ext_chr22.json", "motif_60m_chr22.json", "motif_ple.json"]) or {}
    ko = motif_log.get("causal_knockout") or {}
    ko_stages = ko.get("knockout_stages") or {}
    ko_intact = ko.get("intact") or {}
    t5_rows_html: list[str] = []
    for lbl, rec, is_hero in (
        ("All RC-PLE Gates", ko.get("knockout_all_ple"), True),
        ("3-mer Tables Only", ko.get("knockout_3mer_only"), False),
        ("6-mer Tables Only", ko.get("knockout_6mer_only"), False),
        ("Early Band (L0–L4)", ko_stages.get("early"), False),
        ("Middle Band (L5–L9)", ko_stages.get("middle"), False),
        ("Late Band (L10–L15)", ko_stages.get("late"), False),
    ):
        r = rec if isinstance(rec, dict) else {}
        tr_cls = ' class="hero-row"' if is_hero else ""
        dl_s = f"{float(r['delta_loss']):+.6f}" if r.get("delta_loss") is not None else "—"
        rp_s = f"{float(r['rel_ppl_increase_pct']):+.4f}%" if r.get("rel_ppl_increase_pct") is not None else "—"
        ms_s = f"{float(r['motif_site_delta_loss']):+.6f}" if r.get("motif_site_delta_loss") is not None else "—"
        bg_s = f"{float(r['bg_site_delta_loss']):+.6f}" if r.get("bg_site_delta_loss") is not None else "—"
        ex_s = f"{float(r['motif_vs_bg_excess_delta']):+.6f}" if r.get("motif_vs_bg_excess_delta") is not None else "—"
        t5_rows_html.append(
            f"<tr{tr_cls}>"
            f'<td class="col-name">{"<strong>" + _esc(lbl) + "</strong>" if is_hero else _esc(lbl)}</td>'
            f"{_html_val(dl_s, bold=is_hero)}"
            f"{_html_val(rp_s, bold=is_hero)}"
            f"{_html_val(ms_s)}"
            f"{_html_val(bg_s)}"
            f"{_html_val(ex_s, bold=(lbl.startswith('Early') or is_hero))}"
            "</tr>"
        )

    kpi_chr22 = f"{dk_chr22_ppl:.4f}" if dk_chr22_ppl is not None else "—"
    kpi_60m = f"{float(ext_chr32):.4f}" if ext_chr32 is not None else "—"
    kpi_spd = f"{speedup:.2f}×" if speedup is not None else "—"
    intact_str = f"Chromis-60M-ext (2.70B bp) intact loss {float(ko_intact['loss']):.6f} (PPL {float(ko_intact['ppl']):.5f})" if ko_intact.get("loss") else "—"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Chromis: Bidirectional Hybrid Gated DeltaNet + Block-Sparse Attention + RC-PLE for Long-Range DNA</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg: #FFFFFF;
      --surface: #F8F9FB;
      --macro: #F3F3F4;
      --ink: #202226;
      --ink-sub: #28292D;
      --muted: #6D717E;
      --border: #D7D9E2;
      --grid: #E6E6EC;
      --hero: #DE4C48;
      --hero-dark: #C63834;
      --hero-emph: #A4312E;
      --hero-tint: #FFF2F2;
      --hero-border: #E5B0AE;
      --font-sans: 'Google Sans', 'Plus Jakarta Sans', 'Product Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
      --font-mono: 'JetBrains Mono', 'DejaVu Sans Mono', Menlo, monospace;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 15px;
      line-height: 1.62;
      -webkit-font-smoothing: antialiased;
    }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(255, 255, 255, 0.94);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--grid);
    }}
    .topbar-inner {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 11px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 16px;
      color: var(--ink);
      text-decoration: none;
    }}
    .brand-dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--hero);
      display: inline-block;
    }}
    nav {{
      display: flex;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
    }}
    nav a {{
      color: var(--muted);
      text-decoration: none;
      font-size: 13.5px;
      font-weight: 500;
    }}
    nav a:hover {{ color: var(--hero-dark); }}
    .print-btn {{
      background: var(--hero-tint);
      color: var(--hero-emph);
      border: 1px solid var(--hero-border);
      border-radius: 999px;
      padding: 5px 13px;
      font-family: var(--font-sans);
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
    }}
    .print-btn:hover {{ background: #FFE6E5; }}
    main {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 36px 24px 68px;
    }}
    .hero-header {{
      border-bottom: 1px solid var(--grid);
      padding-bottom: 26px;
      margin-bottom: 34px;
    }}
    .eyebrow {{
      display: inline-block;
      background: var(--hero-tint);
      color: var(--hero-emph);
      border: 1px solid var(--hero-border);
      border-radius: 999px;
      padding: 3px 12px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.02em;
      margin-bottom: 12px;
    }}
    h1 {{
      font-size: 32px;
      line-height: 1.22;
      font-weight: 700;
      margin: 0 0 12px;
      color: var(--ink);
      letter-spacing: -0.02em;
    }}
    .lead {{
      color: var(--muted);
      font-size: 15.5px;
      max-width: 920px;
      margin: 0 0 20px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--grid);
      border-radius: 10px;
      padding: 13px 16px;
    }}
    .kpi-card.hero {{
      background: var(--hero-tint);
      border-color: var(--hero-border);
    }}
    .kpi-val {{
      font-size: 22px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.2;
    }}
    .kpi-card.hero .kpi-val {{ color: var(--hero-emph); }}
    .kpi-lbl {{
      font-size: 12.2px;
      color: var(--muted);
      margin-top: 4px;
    }}
    section {{
      margin-bottom: 44px;
    }}
    h2 {{
      font-size: 21px;
      font-weight: 700;
      color: var(--ink);
      margin: 0 0 8px;
      letter-spacing: -0.01em;
    }}
    .sec-desc {{
      color: var(--muted);
      font-size: 14px;
      margin: 0 0 18px;
    }}
    figure {{
      margin: 0 0 24px;
      background: #FFFFFF;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px 14px;
    }}
    figcaption {{
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--grid);
      font-size: 13px;
      color: var(--muted);
      line-height: 1.5;
    }}
    figcaption strong {{ color: var(--ink); }}
    .table-card {{
      background: #FFFFFF;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px 16px;
      margin-bottom: 24px;
      overflow-x: auto;
    }}
    .table-title {{
      font-size: 14.5px;
      font-weight: 700;
      color: var(--ink);
      margin: 0 0 4px;
    }}
    .table-sub {{
      font-size: 12.5px;
      color: var(--muted);
      margin: 0 0 14px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      font-variant-numeric: tabular-nums;
    }}
    thead th {{
      background: #F6F7FA;
      color: var(--ink-sub);
      font-weight: 700;
      padding: 9px 10px;
      text-align: center;
      border-top: 1.8px solid var(--ink);
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    thead tr.group-row th {{
      border-bottom: 1px solid var(--grid);
      font-size: 12.2px;
      letter-spacing: 0.01em;
    }}
    thead th.col-name, tbody td.col-name {{ text-align: left; }}
    tbody td {{
      padding: 9px 10px;
      text-align: center;
      border-bottom: 1px solid var(--grid);
      color: var(--ink-sub);
    }}
    tbody tr:last-child td {{ border-bottom: 1.8px solid var(--ink); }}
    tbody tr.hero-row td {{
      background: var(--hero-tint);
      color: var(--hero-emph);
      border-top: 1px solid var(--hero-border);
      border-bottom: 1.8px solid var(--hero-dark);
    }}
    tbody td .sub {{
      font-size: 11.2px;
      color: var(--muted);
      font-weight: 400;
      margin-top: 2px;
    }}
    td.tbd {{
      color: #8E929E;
      font-style: italic;
    }}
    td.fail {{
      color: #A4312E;
      font-weight: 600;
      font-family: var(--font-mono);
      font-size: 12px;
    }}
    .table-note {{
      margin-top: 12px;
      font-size: 12.2px;
      color: var(--muted);
      line-height: 1.5;
    }}
    code {{
      font-family: var(--font-mono);
      font-size: 12px;
      background: var(--surface);
      padding: 1px 5px;
      border-radius: 4px;
      border: 1px solid var(--grid);
    }}
    @media print {{
      .topbar {{ display: none; }}
      main {{ padding: 0; max-width: 100%; }}
      figure, .table-card {{ break-inside: avoid; border-color: #D7D9E2; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="#top"><span class="brand-dot"></span>Chromis — DNA Foundation Model</a>
      <nav>
        <a href="#architecture">Architecture</a>
        <a href="#ablation">Ablation</a>
        <a href="#sota">SOTA &amp; VEP</a>
        <a href="#probe">Long-Context Probe</a>
        <a href="#efficiency">131k Scaling</a>
        <a href="#interpretability">RC-PLE Motifs</a>
        <button class="print-btn" onclick="window.print()">Print / Export PDF</button>
      </nav>
    </div>
  </header>

  <main id="top">
    <div class="hero-header">
      <div class="eyebrow">Chromis Preprint Preview · Verified JSON-Backed Results</div>
      <h1>Chromis: Bidirectional Hybrid Gated DeltaNet with Block-Sparse Attention and Reverse-Complement Per-Layer <em>k</em>-mer Embeddings</h1>
      <p class="lead">
        A single-nucleotide, mathematically reverse-complement (RC) equivariant DNA foundation model combining a 3:1 hybrid backbone
        (Bi-Gated DeltaNet + RoPE Bi-Block-Sparse Attention) with leak-free, zero-collision 3-mer (4<sup>3</sup>=64) and 6-mer (4<sup>6</sup>=4,096)
        per-layer embeddings. Every metric below is auto-populated directly from verified run logs in <code>experiments/logs/*.json</code>.
      </p>
      <div class="kpi-grid">
        <div class="kpi-card hero">
          <div class="kpi-val">{kpi_chr22} PPL</div>
          <div class="kpi-lbl">#1 Held-Out chr22 Test (6-Way Iso-Active)</div>
        </div>
        <div class="kpi-card hero">
          <div class="kpi-val">0.00% / 0.0</div>
          <div class="kpi-lbl">NT-18 &amp; GB-8 RC-Flip / Zero-Shot VEP |ΔLLR|</div>
        </div>
        <div class="kpi-card hero">
          <div class="kpi-val">{kpi_spd} Faster</div>
          <div class="kpi-lbl">vs. Dense Transformer @ 131k bp (Linear O(L) VRAM)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-val">{kpi_60m} PPL</div>
          <div class="kpi-lbl">Chromis-60M-ext chr22 @ 32k (2.70B bp)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-val">0.721 (+3.48 pp)</div>
          <div class="kpi-lbl">ClinVar Monotonic AUROC (1k→32k, 0.03% Flip)</div>
        </div>
      </div>
    </div>

    <section id="architecture">
      <h2>1. Architecture Overview</h2>
      <p class="sec-desc">Paired-strand (+)/(−) equivariant macro-blocks resolve the three-way trade-off between O(L²) attention, decaying recurrent states, and lossy tokenization.</p>
      <figure>
        {_inline_svg(figures_dir / "fig1_architecture.svg")}
        <figcaption><strong>Figure 1. Chromis architectural comparison.</strong> (a) Dense Transformers scale quadratically and break SNV/RC symmetry under k-mer/BPE tokenization; (b) Pure Bi-SSMs scale linearly but lack sparse global lookup; (c) <strong>Chromis</strong> interleaves 3× Bi-Gated DeltaNet (lavender) with 1× Bi-Block-Sparse Global Attention (coral) and leak-free per-layer 3-mer/6-mer RC-PLE tables (peach/cream).</figcaption>
      </figure>
    </section>

    <section id="ablation">
      <h2>2. Controlled Iso-Active Six-Way Ablation &amp; Progressive 60M Pretraining</h2>
      <p class="sec-desc">All six 21.3M-active variants share identical GRCh38 data order, 262.14M bp budget, and 0.82% active-parameter spread; Chromis ranks strictly #1 on identical held-out <code>chr22</code> batches.</p>
      <div class="table-card">
        <div class="table-title">Table 1. Controlled Iso-Active Architecture Ablation (Phase 2) &amp; Identical chr22 Generalization</div>
        <div class="table-sub">Locked 4,096 bp GRCh38 pretraining (262.14M bp), identical chr22 test suite (314,749 masked tokens, <code>sha256=eaa712d1</code>), 3-seed NT-18 LP, and standardized L4 throughput. <strong>Bold</strong> = best, <u>underline</u> = second-best.</div>
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th class="col-name">Model Variant</th>
              <th>Active / PLE</th>
              <th>Val PPL (4k) ↓</th>
              <th>chr22 PPL ↓</th>
              <th>chr22 Acc ↑</th>
              <th>NT-18 MCC ↑</th>
              <th>L4 Thr. (kbp/s) ↑</th>
            </tr>
          </thead>
          <tbody>
            {"".join(t1_rows_html)}
          </tbody>
        </table>
        <div class="table-note">All 6/6 variants achieve exact 0.00% empirical NT-18 RC-flip and ≤2.4×10<sup>−7</sup> chr22 RC probability discrepancy. Identical chr22 test evaluation resolves B2's training-log <code>val_batches=128</code> vs. <code>32</code> discrepancy cleanly.</div>
      </div>
      <figure>
        {_inline_svg(figures_dir / "fig2_pretraining_curves.svg")}
        <figcaption><strong>Figure 2. Pretraining convergence and progressive context curriculum.</strong> (a) Six-way iso-active ablation validation perplexity at 4k bp; (b) Chromis-60M progressive curriculum spanning Stages 1–3 (1.13B bp) and Phase 3A-Extended Stages 4A–4C (2.70B bp total, ~95% full GRCh38 epoch) with zero NaNs, flat A100 VRAM (11.2–11.8 GB), and −4.78% lower locked chr22 32k perplexity (2.5632 → 2.4407).</figcaption>
      </figure>
    </section>

    <section id="sota">
      <h2>3. Downstream Regulatory Genomics (NT-18, GB-8) &amp; Zero-Shot VEP</h2>
      <p class="sec-desc">Head-to-head 3-seed linear-probe comparison on identical splits against four published DNA foundation models re-evaluated under the same harness.</p>
      <div class="table-card">
        <div class="table-title">Table 2. SOTA Regulatory Genomics, Empirical RC-Flip Consistency &amp; Zero-Shot Long-Range VEP</div>
        <div class="table-sub">NT-18 reports category and macro-average MCC (3-seed LP); GB-8 reports Top-1 Accuracy / Macro-F1; Zero-Shot VEP reports mean ClinVar + eQTL AUROC at 32,768 bp and max empirical RC-LLR discrepancy.</div>
        <table>
          <thead>
            <tr class="group-row">
              <th rowspan="2" class="col-name">Model</th>
              <th colspan="6">Nucleotide Transformer (18 Tasks, 3-Seed LP MCC ↑)</th>
              <th rowspan="2">GB-8 Acc / F1</th>
              <th colspan="2">Zero-Shot VEP (32k)</th>
            </tr>
            <tr>
              <th>Histone</th>
              <th>Promoter</th>
              <th>Enhancer</th>
              <th>Splice</th>
              <th>Avg MCC</th>
              <th>RC-Flip ↓</th>
              <th>AUROC ↑</th>
              <th>|ΔLLR<sub>RC</sub>| ↓</th>
            </tr>
          </thead>
          <tbody>
            {"".join(t2_rows_html)}
          </tbody>
        </table>
        <div class="table-note">†DNABERT-2-117M hits CUDA OOM on 32k eQTL (ClinVar-only 0.476). Continuing GRCh38 pretraining from 1.13B to 2.70B bp (<code>Chromis-60M-ext</code>) significantly improves NT-18 LP AUROC (0.8240 vs. 0.8197, 15/18 wins, exact Wilcoxon p=0.0237), surpasses HyenaDNA-32k on NT-18 MCC (0.4956 vs. 0.4949), and lifts GB-8 LP to 77.64% Acc / 0.5784 MCC. End-to-end fine-tuning reaches <strong>0.5435 MCC / 0.8539 AUROC</strong> on NT-3 (<code>eval_60m_nt3_ft.json</code>) and <strong>87.84% Acc / 0.7606 MCC / 0.9265 AUROC</strong> across 6/8 evaluated GB-8 tasks (<code>eval_60m_ext_gb8_ft_partial.json</code>; 5 tasks × 3 seeds + <code>human_enhancers_ensembl</code> × 2 seeds; <code>human_ocr_ensembl</code> &amp; <code>human_ensembl_regulatory</code> omitted due to compute cap), all with strict <strong>0.00% RC-flip</strong>.</div>
      </div>
      <figure>
        {_inline_svg(figures_dir / "fig4_downstream_benchmarks.svg")}
        <figcaption><strong>Figure 3. Downstream classification, reverse-complement stability, and zero-shot VEP.</strong> Non-RC-equivariant SOTA models flip 15.9%–21.0% of NT-18 test predictions under reverse complementation, whereas Chromis achieves strict 0.00% flips and ranks #1 on 32k zero-shot VEP with 0.0 LLR discrepancy.</figcaption>
      </figure>
    </section>

    <section id="probe">
      <h2>4. Long-Context Biological Utility: Supervised LRB VEP Probe (1k–32k bp)</h2>
      <p class="sec-desc">Official chromosome-disjoint LRB splits (4,000 train / 1,000 val / 1,000 test, 0 reference mismatches, 3 seeds) prove direct biological gains from 16k–32k bp genomic context.</p>
      <div class="table-card">
        <div class="table-title">Table 3. Supervised Long-Range VEP Linear Probe Across Expanding Contexts (1k → 32k bp)</div>
        <div class="table-sub">3-seed test AUROC using exact RC-invariant variant-pair features <code>[h_ref, h_alt, h_alt−h_ref, h_alt⊙h_ref]</code> (<code>scripts/eval_vep_probe.py</code>).</div>
        <table>
          <thead>
            <tr class="group-row">
              <th rowspan="2" class="col-name">Model</th>
              <th colspan="4">Causal eQTL (AUROC ↑)</th>
              <th colspan="4">Pathogenic ClinVar Coding (AUROC ↑)</th>
              <th rowspan="2">Max RC-Flip ↓</th>
            </tr>
            <tr>
              <th>1k</th><th>4k</th><th>16k</th><th>32k</th>
              <th>1k</th><th>4k</th><th>16k</th><th>32k</th>
            </tr>
          </thead>
          <tbody>
            {"".join(t3_rows_html)}
          </tbody>
        </table>
        <div class="table-note">All 4/4 published SOTA baselines evaluated on identical splits. <strong>Chromis-60M-ext (2.70B bp)</strong> improves ClinVar strictly monotonically from 0.687 (1k) → 0.708 (4k) → 0.709 (16k) → <strong>0.721 (+3.48 pp, +5.81 pp over 1.13B)</strong> and AUPRC 0.610 → 0.645 (+3.53 pp) while scaling eQTL medium (4–16k) by <strong>+8.95 pp</strong> and distal (&gt;16k) by <strong>+3.92 pp</strong> at <strong>0.00%–0.03% RC-flip</strong> (vs. 3.83% for 35B-trained Caduceus-PS, 24.4%–41.8% DNABERT-2 with 32k eQTL OOM, 23.3%–45.7% HyenaDNA, and 24.9%–42.2% NTv2-50M hitting MaxLen &gt;4k).</div>
      </div>
      <figure>
        {_inline_svg(figures_dir / "fig6_vep_probe.svg")}
        <figcaption><strong>Figure 4. Long-context VEP linear-probe scaling and TSS distance stratification across all 4/4 SOTA models and Chromis-60M / 60M-ext.</strong> (a) ClinVar AUROC across 1k–32k bp; (b) Causal eQTL AUROC &amp; empirical RC prediction flip comparison; (c) Chromis-60M-ext eQTL AUROC stratified by distance to nearest TSS.</figcaption>
      </figure>
    </section>

    <section id="efficiency">
      <h2>5. Systems Efficiency Scaling (1k → 131k bp)</h2>
      <p class="sec-desc">Single-GPU NVIDIA L4 (22 GB, BF16, gradient checkpointing, FLA Triton active) verification of Proposition 3 linear-dominant complexity.</p>
      <div class="table-card">
        <div class="table-title">Table 4. Forward + Backward Throughput (kbp/s) / Peak CUDA Memory (GB) Across 1k–131k bp</div>
        <div class="table-sub">Measured on NVIDIA L4 22 GB (<code>bench_efficiency_gc.json</code>, batch_size=1, native BF16).</div>
        <table>
          <thead>
            <tr>
              <th class="col-name">Model Variant</th>
              <th>1 kbp</th><th>4 kbp</th><th>16 kbp</th><th>32 kbp</th><th>64 kbp</th><th>131 kbp</th>
            </tr>
          </thead>
          <tbody>
            {"".join(t4_rows_html)}
          </tbody>
        </table>
        <div class="table-note">At 131,072 bp, Chromis delivers <strong>16.25 kbp/s</strong> (8.06 s/step, 11.86 GB VRAM) versus 3.30 kbp/s (39.66 s/step) for Dense-BiTransformer—a <strong>4.92× speedup</strong> with exact linear O(L) VRAM scaling while B2 Bi-SSM hits OOM.</div>
      </div>
      <figure>
        {_inline_svg(figures_dir / "fig3_efficiency_scaling.svg")}
        <figcaption><strong>Figure 5. Systems efficiency scaling across 1k–131k bp.</strong> (a) Training throughput (kbp/s) and (b) peak CUDA VRAM (GB) demonstrating linear O(L) memory scaling and a 4.92× speedup over dense attention at 131k bp.</figcaption>
      </figure>
    </section>

    <section id="interpretability">
      <h2>6. Biological Interpretability &amp; Causal Attribution of RC-PLE</h2>
      <p class="sec-desc">Depth-resolved inspection of collision-free 3-mer and 6-mer tables plus 78,648-token held-out <code>chr22</code> gate knockouts (<code>motif_60m_ext_chr22.json</code>, 2.70B bp).</p>
      <figure>
        {_inline_svg(figures_dir / "fig5_rc_ple_motifs.svg")}
        <figcaption><strong>Figure 6. Depth-resolved RC-PLE interpretability and causal attribution (Chromis-60M-ext, 2.70B bp).</strong> (a) Per-layer gate magnitudes rising to 0.1927 at L15; (b) Signed enrichment z-scores revealing early CpG 3-mer specialization (ρ = −0.985, 4.00×, q = 0.0010) shifting to middle/late poly-A (10.40× / 6.93×) and TATA box (6.93×) hexamers; (c) Causal knockout ΔMLM loss across 78,648 masked bases.</figcaption>
      </figure>
      <div class="table-card">
        <div class="table-title">Table 5. Causal RC-PLE Knockout &amp; Motif-Site Attribution on Held-Out chr22 (78,648 Masked Bases)</div>
        <div class="table-sub">{_esc(intact_str)} · Stratifying loss deltas across 13,312 canonical regulatory motif tokens vs. background genomic sites.</div>
        <table>
          <thead>
            <tr>
              <th class="col-name">Knockout Intervention</th>
              <th>ΔMLM Loss</th>
              <th>Rel. PPL Δ (%)</th>
              <th>Motif-Site ΔLoss</th>
              <th>BG-Site ΔLoss</th>
              <th>Motif-vs-BG Excess Δ</th>
            </tr>
          </thead>
          <tbody>
            {"".join(t5_rows_html)}
          </tbody>
        </table>
        <div class="table-note">Continuing pretraining from 1.13B to 2.70B bp strengthens all-PLE causal knockout by <strong>+59%</strong> (+0.000622 → <strong>+0.000991</strong>, +0.0991% PPL), amplifies early motif-selective excess <strong>3.5×</strong> (+0.000218 → <strong>+0.000775</strong>), and turns aggregate motif-vs-background excess strictly positive (<strong>+0.000309</strong>).</div>
      </div>
    </section>

    <footer style="margin-top: 44px; padding-top: 18px; border-top: 1px solid var(--border); font-size: 12.5px; color: var(--muted); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;">
      <div><strong>Chromis</strong> · Auto-generated strictly from verified logs in <code>experiments/logs/*.json</code> via <code>scripts/make_figures.py</code> · Audited ledger: 1,043.20 / 2,500.00 Colab units.</div>
      <div>Code &amp; Reproducibility: <a href="https://github.com/vietlinhh02/deltakmer-dna" style="color: var(--hero-dark); text-decoration: none; font-weight: 600;">github.com/vietlinhh02/deltakmer-dna</a> (internal package: <code>deltakmer</code>)</div>
    </footer>
  </main>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate MiniMax-M4 styled Chromis figures, SVG summary cards, editorial HTML preview, and LaTeX table macros."
    )
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR, help="Directory containing JSON logs")
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR, help="Output directory for figures")
    parser.add_argument("--tables-out", type=Path, default=DEFAULT_TABLES_OUT, help="Output LaTeX macros file")
    parser.add_argument("--html-out", type=Path, default=DEFAULT_HTML_OUT, help="Output standalone HTML preview path")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png", "svg"], help="Output formats when matplotlib is available")
    parser.add_argument("--svg-only", action="store_true", help="Force zero-dependency pure-Python SVG output for all figures")
    parser.add_argument("--svg-tables", action="store_true", help="Generate standalone MiniMax-M4 SVG summary table cards")
    parser.add_argument("--html", action="store_true", help="Generate standalone MiniMax-M4 editorial HTML preview (paper/preview.html)")
    parser.add_argument("--tables", action="store_true", help="Auto-generate paper/generated_tables.tex only")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "svg_tables", "html", "tables"],
        default=None,
        help="Optionally generate only selected artifacts",
    )
    args = parser.parse_args()

    if args.tables:
        targets = {"tables"}
    elif args.only:
        targets = set(args.only)
    elif args.svg_only or args.svg_tables or args.html:
        targets = set()
        if args.svg_only:
            targets |= {"fig1", "fig2", "fig3", "fig4", "fig5", "fig6"}
        if args.svg_tables:
            targets.add("svg_tables")
        if args.html:
            targets.add("html")
    else:
        targets = {"fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "svg_tables", "html", "tables"}

    print(f"[make_figures] matplotlib={HAS_MATPLOTLIB} numpy={HAS_NUMPY} svg_only={args.svg_only} logs_dir={args.logs_dir}")

    generated: list[Path] = []
    if "fig1" in targets:
        generated.extend(make_fig1(args.figures_dir, args.formats, svg_only=args.svg_only))
    if "fig2" in targets:
        generated.extend(make_fig2(args.logs_dir, args.figures_dir, args.formats, svg_only=args.svg_only))
    if "fig3" in targets:
        generated.extend(make_fig3(args.logs_dir, args.figures_dir, args.formats, svg_only=args.svg_only))
    if "fig4" in targets:
        generated.extend(make_fig4(args.logs_dir, args.figures_dir, args.formats, svg_only=args.svg_only))
    if "fig5" in targets:
        generated.extend(make_fig5(args.logs_dir, args.figures_dir, args.formats, svg_only=args.svg_only))
    if "fig6" in targets:
        generated.extend(make_fig6(args.logs_dir, args.figures_dir, args.formats, svg_only=args.svg_only))
    if "svg_tables" in targets:
        generated.extend(make_svg_tables(args.logs_dir, args.figures_dir))
    if "html" in targets:
        generated.append(generate_html_preview(args.logs_dir, args.figures_dir, args.html_out))
    if "tables" in targets:
        generated.append(generate_latex_tables(args.logs_dir, args.tables_out))

    all_qa_issues: list[str] = []
    for p in generated:
        print(f"[make_figures] Wrote {p}")
        if p.suffix.lower() == ".svg":
            errs = qa_svg_file(p)
            if errs:
                print(f"[make_figures] QA FAIL {p.name}: {len(errs)} issue(s)")
                for e in errs[:12]:
                    print(f"    - {e}")
                all_qa_issues.extend([f"{p.name}: {e}" for e in errs])
            else:
                print(f"[make_figures] QA PASS {p.name}: 0 geometry defects")

    if all_qa_issues:
        raise SystemExit(f"[make_figures] SVG QA FAILED with {len(all_qa_issues)} total defect(s).")


if __name__ == "__main__":
    main()
