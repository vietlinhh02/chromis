#!/usr/bin/env python3
"""Generate Chromis figures and manuscript tables from experiment logs."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOGS_DIR = REPO_ROOT / "experiments" / "logs"
DEFAULT_FIGURES_DIR = REPO_ROOT / "paper" / "figures"
DEFAULT_TABLES_OUT = REPO_ROOT / "paper" / "generated_tables.tex"
DEFAULT_HTML_OUT = REPO_ROOT / "paper" / "preview.html"
RESEARCH_STYLE = REPO_ROOT / "paper" / "research-template.css"

# =============================================================================
# Figure palette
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
    "hero": "#087F75",
    "hero_dark": "#08665E",
    "hero_emph": "#125F58",
    "hero_tint": "#E5F3EF",
    "hero_border": "#A8CECA",
    "hero_border_soft": "#D2E8E4",
    "slate1": "#4C4E57",
    "slate2": "#6D717E",
    "slate3": "#787A86",
    "slate4": "#8E929E",
    "slate5": "#B2B5C0",
}

VARIANT_STYLES: dict[str, dict[str, Any]] = {
    "transformer": {"label": "B1: Dense-BiTransformer", "color": MM["slate5"], "marker": "s", "ls": "--", "dash": "5,3"},
    "bi_ssm": {"label": "B2: Bi-SSM (Caduceus-like)", "color": MM["slate4"], "marker": "^", "ls": "-.", "dash": "6,3,1.5,3"},
    "pure_deltanet": {"label": "B3: Pure-BiDeltaNet", "color": MM["slate3"], "marker": "D", "ls": ":", "dash": "2.5,2.5"},
    "hybrid_no_ple": {"label": "B4: Hybrid-BiDeltaNet-SA", "color": MM["slate2"], "marker": "v", "ls": "-", "dash": ""},
    "deltakmer_input_only": {"label": "B4+: Input-Only PLE", "color": MM["slate1"], "marker": "P", "ls": "--", "dash": "4,2.5"},
    "deltakmer": {"label": "Chromis (Ours)", "color": MM["hero"], "marker": "o", "ls": "-", "dash": ""},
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
# HTML chart rendering
# =============================================================================


_FIGURE_CSS = """
html, body { margin: 0; padding: 0; }
@media print { main.surface { break-inside: avoid; } }
main.surface {
  width: var(--width); min-height: var(--height);
  position: relative; overflow: hidden; background: var(--wash);
}
.surface.prose { padding: 26px 32px; }
.prose header { margin-bottom: 19px; border-bottom: 1px solid var(--rule); padding-bottom: 14px; }
.prose h1 { margin: 0 0 8px; font-size: 28px; letter-spacing: -.02em; color: var(--ink); }
.prose p { margin: 0; color: var(--muted); font-size: 14px; line-height: 1.5; }
.chart-heading {
  position: absolute; inset: 14px 24px auto; height: 60px;
  border-bottom: 1px solid var(--rule);
}
.chart-heading h1 { font-size: 24px; margin: 0 0 5px; letter-spacing: -.02em; }
.chart-heading p { margin: 0; font-size: 14px; color: var(--muted); }
.table-note { padding-top: 13px; }
.chart-label { position: absolute; white-space: nowrap; line-height: 1; }
.chart-mark { position: absolute; }
table { width: 100%; border-collapse: collapse; table-layout: auto; font-size: 12px; }
thead { border-bottom: 1px solid var(--rule); color: var(--muted); }
th, td { padding: 12px 8px; text-align: right; vertical-align: middle; }
th:first-child, td:first-child { text-align: left; }
tbody tr { border-bottom: 1px solid var(--rule-soft); }
tbody tr.highlight { background: var(--highlight); color: #104e9d; font-weight: 700; }
tbody th { font-weight: 650; }
tbody th small { display: block; margin-top: 3px; font-weight: 400; color: var(--muted); }
"""


def _write_figure(
    path: Path, title: str, size: tuple[int, int], body: str, *,
    prose: bool = False, stylesheet: str = "",
) -> Path:
    width, height = size
    style = f"@page {{ size: {width}px {height + 3}px; margin: 0; }}\n{_FIGURE_CSS}{stylesheet}"
    theme = _esc(Path(os.path.relpath(RESEARCH_STYLE, path.parent)).as_posix())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<link rel="stylesheet" href="{theme}">
<style>{style}</style>
</head>
<body>
<main class="surface{' prose' if prose else ''}" aria-label="{_esc(title)}"
      style="--width:{width}px;--height:{height}px">{body}</main>
</body>
</html>
""",
        encoding="utf-8",
    )
    return path


class _Chart:
    """Draw data marks and selectable labels with HTML elements styled by CSS."""

    def __init__(self, width: int, height: int, title: str) -> None:
        self.w = width
        self.h = height
        self.title = title
        self.body: list[str] = []

    def rect(
        self, x: float, y: float, w: float, h: float, *,
        rx: float = 0, fill: str = "transparent",
    ) -> None:
        self.body.append(
            '<div class="chart-mark" aria-hidden="true" '
            f'style="left:{x:.2f}px;top:{y:.2f}px;width:{w:.2f}px;height:{h:.2f}px;'
            f'border-radius:{rx}px;background:{fill}"></div>'
        )

    def line(
        self, x1: float, y1: float, x2: float, y2: float,
        stroke: str, sw: float = 1, dash: str = "",
    ) -> None:
        length = math.hypot(x2 - x1, y2 - y1)
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        paint = stroke
        if dash:
            on, off, *_ = [float(value) for value in dash.split(",")]
            paint = (
                f"repeating-linear-gradient(90deg,{stroke} 0 {on}px,"
                f"transparent {on}px {on + off}px)"
            )
        self.body.append(
            '<div class="chart-mark" aria-hidden="true" '
            f'style="left:{x1:.2f}px;top:{y1 - sw / 2:.2f}px;width:{length:.2f}px;'
            f'height:{sw}px;background:{paint};'
            f'transform-origin:0 50%;transform:rotate({angle:.3f}deg)"></div>'
        )

    def polyline(
        self, points: list[tuple[float, float]], stroke: str, sw: float, dash: str,
    ) -> None:
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            self.line(x1, y1, x2, y2, stroke, sw, dash)

    def circle(self, x: float, y: float, radius: float, fill: str) -> None:
        self.rect(x - radius, y - radius, 2 * radius, 2 * radius, rx=radius, fill=fill)

    def text(
        self, x: float, y: float, label: str, size: float = 14, weight: str = "400",
        fill: str = "#15294d", anchor: str = "start",
    ) -> None:
        offset = {"start": 0, "middle": -50, "end": -100}[anchor]
        self.body.append(
            f'<span class="chart-label" style="left:{x:.2f}px;top:{y:.2f}px;'
            f'font-size:{size}px;font-weight:{weight};color:{fill};'
            f'transform:translate({offset}%,-82%)">{_esc(label)}</span>'
        )

    def save(self, path: Path) -> Path:
        return _write_figure(path, self.title, (self.w, self.h), "\n".join(self.body))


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
        return _blend_hex("#FFFFFF", "#1768d2", min(1.0, z / max(vlim, 1e-6)))
    return _blend_hex("#FFFFFF", "#c66d52", min(1.0, -z / max(vlim, 1e-6)))


# =============================================================================
# Publication figures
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



@dataclass(frozen=True)
class _Series:
    name: str
    points: list[tuple[float, float]]
    color: str
    dash: str = ""


@dataclass(frozen=True)
class _Panel:
    title: str
    box: tuple[int, int, int, int]
    x_ticks: list[tuple[float, str]]
    y_ticks: list[float]
    x_label: str
    y_format: str = ".2f"


ACCENT = "#1768d2"
INK = "#15294d"
MUTED = "#435a7b"
GRID = "#d2e0ee"
PALETTE = ["#62778f", "#b85a37", "#268674", "#8c5880", "#6284aa", ACCENT]
VEP_TICKS = [(math.log2(n), f"{n // 1024}k") for n in VEP_LENGTHS]


def _heading(doc: _Chart, title: str, detail: str) -> None:
    doc.body.append(
        f'<header class="chart-heading"><h1>{_esc(title)}</h1><p>{_esc(detail)}</p></header>'
    )


def _plot(doc: _Chart, panel: _Panel, series: list[_Series], *, markers: bool = True) -> None:
    left, top, width, height = panel.box
    xmin, xmax = panel.x_ticks[0][0], panel.x_ticks[-1][0]
    ymin, ymax = panel.y_ticks[0], panel.y_ticks[-1]

    def x_pos(value: float) -> float:
        return left + (value - xmin) / (xmax - xmin) * width

    def y_pos(value: float) -> float:
        return top + (ymax - value) / (ymax - ymin) * height

    doc.text(left - 30, top - 17, panel.title, size=17, weight="700", fill=INK)
    for tick in panel.y_ticks:
        y = y_pos(tick)
        doc.line(left, y, left + width, y, stroke=GRID, sw=1)
        doc.text(left - 9, y + 4, format(tick, panel.y_format), 13, fill=MUTED, anchor="end")
    for tick, label in panel.x_ticks:
        doc.text(x_pos(tick), top + height + 21, label, 13, fill=MUTED, anchor="middle")
    doc.text(left + width / 2, top + height + 45, panel.x_label, 14, fill=MUTED, anchor="middle")
    inset = f"{top - 5}px {doc.w - left - width - 5}px {doc.h - top - height - 5}px {left - 5}px"
    doc.body.append(f'<div style="position:absolute;inset:0;clip-path:inset({inset})">')
    for item in series:
        points = [(x_pos(x), y_pos(y)) for x, y in item.points]
        doc.polyline(points, stroke=item.color, sw=3 if item.color == ACCENT else 2, dash=item.dash)
        if markers:
            for x, y in points:
                doc.circle(x, y, 3.6, fill=item.color)
    doc.body.append("</div>")


def _legend(doc: _Chart, series: list[_Series], y: int) -> None:
    for i, item in enumerate(series):
        left = 28 + i % 3 * 294
        top = y + i // 3 * 24
        doc.line(left, top - 4, left + 24, top - 4, item.color, 3, item.dash)
        doc.circle(left + 12, top - 4, 3.5, item.color)
        doc.text(left + 34, top, item.name, 14, fill=INK)


def _context_ticks(lengths: list[int]) -> list[tuple[float, str]]:
    return [(math.log2(n), "131k" if n == 131072 else f"{n // 1024}k") for n in lengths]


_ARCHITECTURE_CSS = """
.architecture header { margin-bottom: 12px; padding-bottom: 8px; }
.architecture header h1 { font-size: 20px; margin: 0; }
.arch {
  display: grid; grid-template-columns: 1fr 1.75fr 1.12fr; gap: 21px;
  align-items: stretch;
}
.arch section { position: relative; padding: 12px; border: 1px solid var(--rule-soft); }
.arch section:not(:last-child)::after {
  content: "→"; position: absolute; top: 46%; right: -19px;
  color: var(--blue); font-size: 17px; font-weight: 700;
}
.arch h2, .layer-detail h2 { margin: 0 0 9px; font-size: 16px; color: var(--blue); }
.arch p, .layer-detail p { font-size: 12px; line-height: 1.36; }
.arch .mix { background: var(--strip); border-color: var(--rule); }
.arch .rail {
  margin: 8px 0; padding: 5px 7px; display: flex; align-items: center;
  justify-content: space-between; gap: 4px; background: #f8fbff;
  border-left: 2px solid var(--blue); font-size: 11px;
}
.rail em { color: var(--muted); font-style: normal; }
.arch .reverse { border-left-color: var(--coral); }
.layers {
  list-style: none; padding: 0; display: grid; gap: 5px;
  grid-template-columns: repeat(4, minmax(0, 1fr)); margin: 8px 0;
}
.layers li {
  display: grid; place-content: center; min-height: 49px; padding: 4px;
  background: #f8fbff; border: 1px solid var(--rule-soft);
  color: var(--ink); font-size: 11px; text-align: center;
}
.layers li span { font-size: 10px; color: var(--muted); }
.layers .sparse { background: var(--highlight); border-color: var(--rule); color: #104e9d; }
.heads div + div { margin-top: 10px; border-top: 1px solid var(--rule-soft); padding-top: 8px; }
.heads b { display: block; font-size: 12px; margin-bottom: 3px; }
.layer-detail { margin-top: 12px; border-top: 1px solid var(--rule); padding-top: 9px; }
.layer-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.layer-steps div { padding: 6px 8px; background: var(--strip); }
.layer-steps b { display: block; margin-bottom: 3px; font-size: 12px; }
"""


def _generate_fig1_html(out_path: Path) -> Path:
    title = "Chromis architecture"
    body = """
<div class="architecture">
  <header><h1>Chromis architecture</h1></header>
  <div class="arch">
    <section>
      <h2>Paired inputs</h2>
      <p>One token per base, with matched sequence coordinates.</p>
      <div class="rail"><b>Forward stream</b><em>Base tokens</em></div>
      <div class="rail reverse"><b>Complement stream</b><em>Aligned</em></div>
      <p>Both streams use the same token embedding table.</p>
    </section>
    <section class="mix">
      <h2>Shared backbone</h2>
      <p>A four-layer block processes both streams in sequence.</p>
      <ol class="layers">
        <li><b>DeltaNet</b><span>Layer 1</span></li>
        <li><b>DeltaNet</b><span>Layer 2</span></li>
        <li><b>DeltaNet</b><span>Layer 3</span></li>
        <li class="sparse"><b>Sparse attention</b><span>Layer 4</span></li>
      </ol>
      <p>DeltaNet scans in both directions. Sparse attention uses neighboring
        blocks and selected distant blocks.</p>
    </section>
    <section class="heads">
      <h2>Task heads</h2>
      <div><b>Masked bases</b><p>Align complementary base labels and average
        strand logits. Output: a distribution at each position.</p></div>
      <div><b>Sequence classification</b><p>Average the strands, pool valid positions,
        then predict sequence labels.</p></div>
    </section>
  </div>
  <section class="layer-detail">
    <h2>Inside each layer</h2>
    <div class="layer-steps">
      <div><b>1 · Gated k-mer input</b><p>Add 3-mer and 6-mer features derived
        from the observed input.</p></div>
      <div><b>2 · Sequence mixer</b><p>Apply RC-RMSNorm, run the configured
        sequence mixer and add a residual.</p></div>
      <div><b>3 · Feed-forward block</b><p>Apply RC-RMSNorm and RC-SwiGLU
        with a second residual.</p></div>
    </div>
  </section>
</div>
"""
    return _write_figure(
        out_path, title, (900, 426), body, prose=True, stylesheet=_ARCHITECTURE_CSS,
    )


def _generate_fig2_html(logs_dir: Path, out_path: Path) -> list[Path]:
    ablations, stages = _collect_fig2_data(logs_dir)
    if not ablations or not stages:
        return []
    doc = _Chart(900, 459, "Pretraining convergence")
    _heading(doc, "Pretraining convergence", "Validation perplexity on GRCh38. Each stage is drawn separately.")
    variants = [
        _Series(VARIANT_STYLES[row["variant"]]["label"].replace(" (Ours)", ""),
                row["pts"], PALETTE[i], VARIANT_STYLES[row["variant"]]["dash"])
        for i, row in enumerate(ablations)
    ]
    curriculum = [
        _Series(row["label"], [(x / 1000, y) for x, y in row["pts"]],
                ACCENT if i >= 3 else "#6f849c")
        for i, row in enumerate(stages)
    ]
    limits = [y for row in variants for _, y in row.points]
    y_max = max(3.5, math.ceil(max(limits) * 5) / 5)
    _plot(doc, _Panel("A  Architecture ablation", (73, 124, 337, 199),
                      [(i, str(i)) for i in (0, 60, 120, 180, 240, 270)],
                      [2.5 + (y_max - 2.5) * i / 4 for i in range(5)],
                      "Processed bases (millions)", ".1f"), variants, markers=False)
    stage_values = [y for row in curriculum for _, y in row.points]
    stage_top = max(3.2, math.ceil(max(stage_values) * 5) / 5)
    stage_bottom = min(2.5, math.floor(min(stage_values) * 5) / 5)
    _plot(doc, _Panel("B  60M pretraining stages", (510, 124, 350, 199),
                      [(i, f"{i:g}") for i in (0, .5, 1, 1.5, 2, 2.5, 2.75)],
                      [stage_bottom + (stage_top - stage_bottom) * i / 4 for i in range(5)],
                      "Processed bases (billions)"), curriculum, markers=False)
    doc.text(850, 143, "4C: new draw", 12, weight="700", fill=ACCENT, anchor="end")
    _legend(doc, variants, 397)
    doc.text(28, 440, "Panel B: each segment uses its own validation draw; 4C uses seed 342 (8 batches).", 13, fill=MUTED)
    return [doc.save(out_path)]


def _generate_fig3_html(logs_dir: Path, out_path: Path) -> list[Path]:
    raw = _read_json(logs_dir / "bench_efficiency_gc.json")
    if not raw:
        return []
    data = _parse_efficiency_log(raw)
    doc = _Chart(900, 455, "Systems efficiency")
    _heading(doc, "Systems efficiency by context length", "NVIDIA L4, BF16, batch size 1, gradient checkpointing.")
    series_by_metric = [[], []]
    for i, variant in enumerate(VARIANT_ORDER):
        style = VARIANT_STYLES[variant]
        color = ACCENT if variant == "deltakmer" else PALETTE[i]
        records = [(math.log2(n), data[variant][n]) for n in EFFICIENCY_LENGTHS
                   if n in data.get(variant, {}) and not data[variant][n].get("oom")]
        for target, get_value in zip(series_by_metric, [_get_eff_kbp, lambda row: row.get("peak_vram_gb")]):
            points = [(length, value) for length, row in records if (value := get_value(row)) is not None]
            target.append(_Series(style["label"].replace(" (Ours)", ""), points, color, style["dash"]))
    for title, left, ticks, series in [
        ("A  Throughput (kbp/s)", 73, [0, 5, 10, 15, 20, 25], series_by_metric[0]),
        ("B  Peak GPU memory (GB)", 510, [0, 3, 6, 9, 12], series_by_metric[1]),
    ]:
        maximum = max(value for row in series for _, value in row.points)
        while ticks[-1] < maximum:
            ticks.append(ticks[-1] + ticks[1])
        _plot(doc, _Panel(title, (left, 124, 350, 195), _context_ticks(EFFICIENCY_LENGTHS),
                          ticks, "Context length (bp)", ".0f"), series)
    _legend(doc, series_by_metric[0], 390)
    doc.text(28, 434, "Out-of-memory runs are omitted. The lines stop at the last measured context.", 13, fill=MUTED)
    return [doc.save(out_path)]


def _generate_fig4_html(logs_dir: Path, out_path: Path) -> list[Path]:
    nt_rows, vep_rows = _collect_fig4_data(logs_dir)
    if not nt_rows or not vep_rows:
        return []
    doc = _Chart(900, 520, "Downstream benchmark comparisons")
    _heading(doc, "Downstream benchmark comparisons", "NT-18 frozen linear probes and zero-shot variant scores.")
    doc.text(27, 105, "A  NT-18 across models", 17, "700", INK)
    doc.text(216, 134, "Mean MCC", 14, "700", INK)
    doc.text(385, 134, "RC flips", 14, "700", INK)
    for i, row in enumerate(sorted(nt_rows, key=lambda item: -item["mcc"])):
        y = 157 + i * 25
        color = ACCENT if row["hero"] else INK
        if i % 2 == 0:
            doc.rect(24, y - 15, 429, 23, rx=3, fill="#F1F5F5")
        doc.text(32, y, row["label"], 14, "700" if row["hero"] else "400", color)
        value = row["mcc"]
        doc.line(214, y - 5, 214 + value * 145, y - 5, color, 3)
        doc.text(307, y, f"{value:.3f}", 13, fill=color)
        flip = row["rc_flip"]
        doc.text(438, y, "—" if flip is None else f"{flip:.2f}%", 13, fill=color, anchor="end")
    vep_series = [
        _Series(row["label"], [(math.log2(n), value) for n, value in row["pts"]],
                ACCENT if row["hero"] else PALETTE[i], "" if row["hero"] else "5,3")
        for i, row in enumerate(vep_rows)
    ]
    _plot(doc, _Panel("B  Zero-shot VEP AUROC", (524, 124, 335, 225), VEP_TICKS,
                      [.42, .46, .50, .54, .58], "Context length (bp)"), vep_series)
    for i, row in enumerate(vep_series):
        x, y = 493 + i % 2 * 194, 421 + i // 2 * 23
        doc.line(x, y - 4, x + 20, y - 4, row.color, 3, row.dash)
        doc.text(x + 26, y, row.name, 13, fill=INK)
    doc.text(28, 498, "RC flips are observed label changes after reverse complementation.", 13, fill=MUTED)
    return [doc.save(out_path)]


def _generate_fig5_html(logs_dir: Path, out_path: Path) -> list[Path]:
    data = _read_json(logs_dir / "motif_60m_ext_chr22.json")
    if not data:
        return []
    layers = data["layers"]
    doc = _Chart(900, 574, "Embedding gates, motif enrichment, and interventions")
    _heading(doc, "What the embedding pathway contributes", "Chromis-60M-ext. Motif enrichment and interventions on chr22.")
    gates = [(row["layer"], row["gate"]["mean_abs"]) for row in layers]
    _plot(doc, _Panel("A  Mean absolute gate", (68, 121, 317, 137),
                      [(i, str(i)) for i in (0, 3, 6, 9, 12, 15)],
                      [.06, .10, .14, .18, .22], "Layer"),
          [_Series("RC-PLE", gates, ACCENT)])
    _motif_heatmap(doc, layers)
    knockout = data["causal_knockout"]
    rows = [("All RC-PLE", knockout["knockout_all_ple"]),
            ("3-mers", knockout["knockout_3mer_only"]),
            ("6-mers", knockout["knockout_6mer_only"])]
    rows.extend((key.title(), val) for key, val in knockout["knockout_stages"].items())
    doc.text(28, 350, "C  Loss change after knockout", 17, "700", INK)
    doc.text(28, 372, "Held-out masked-token loss, ×10⁻⁴", 14, fill=MUTED)
    metrics = [("delta_loss", "All sites", ACCENT), ("motif_site_delta_loss", "Motif sites", "#826536")]
    values = [row[key] * 1e4 for _, row in rows for key, _, _ in metrics]
    lo, hi = min(0, min(values)), max(values)
    scale = 572 / (hi - lo or 1)
    origin = 155 - lo * scale
    doc.line(origin, 390, origin, 524, GRID, 1)
    doc.text(766, 375, "All sites", 11, "700", ACCENT, "end")
    doc.text(860, 375, "Motif sites", 11, "700", "#826536", "end")
    for i, (label, row) in enumerate(rows):
        y = 399 + i * 23
        doc.text(28, y + 5, label, 14, fill=INK)
        for j, (key, _, color) in enumerate(metrics):
            value = row[key] * 1e4
            end = origin + value * scale
            doc.line(origin, y + j * 11, end, y + j * 11, color, 5)
            doc.text(766 + j * 94, y + 8, f"{value:+.1f}", 12, fill=color, anchor="end")
    _legend(doc, [_Series(label, [], color) for _, label, color in metrics], 552)
    return [doc.save(out_path)]


def _motif_heatmap(doc: _Chart, layers: list[dict[str, Any]]) -> None:
    doc.text(447, 104, "B  Motif enrichment", 17, "700", INK)
    families = [("3mer", "cpg_3mer"), *[
        ("6mer", name) for name in layers[0]["kmers"]["6mer"]["motif_enrichment"]
        if name != "all_biological_motifs"
    ]]
    matrix = [[row["kmers"][scale]["motif_enrichment"][name]["mean_zscore"] for row in layers]
              for scale, name in families]
    limit = max(1, max(abs(value) for row in matrix for value in row))
    for i, ((_, family), values) in enumerate(zip(families, matrix)):
        y = 120 + i * 17
        label = "CpG 3-mer" if family == "cpg_3mer" else family.replace("_", " ")
        doc.text(548, y + 12, label, 12, fill=INK, anchor="end")
        for j, value in enumerate(values):
            doc.rect(555 + j * 18, y, 17, 16, fill=_diverging_color(value, limit))
    for j in (0, 3, 6, 9, 12, 15):
        doc.text(563 + j * 18, 301, str(j), 11, fill=MUTED, anchor="middle")
    for j in range(36):
        doc.rect(594 + 5 * j, 314, 5, 8, fill=_diverging_color((2 * j / 35 - 1) * limit, limit))
    doc.text(586, 322, f"−{limit:.1f}", 11, fill=MUTED, anchor="end")
    doc.text(782, 322, f"+{limit:.1f}", 11, fill=MUTED)
    doc.text(684, 339, "Mean z-score", 12, fill=MUTED, anchor="middle")


def _generate_fig6_html(logs_dir: Path, out_path: Path) -> list[Path]:
    rows = _collect_fig6_data(logs_dir)
    if not rows:
        return []
    doc = _Chart(900, 649, "Supervised variant-effect probes")
    _heading(doc, "Supervised variant-effect probes", "Chromosome-disjoint linear probing across context lengths.")
    for task, title, left, ticks in [
        ("clinvar", "A  ClinVar coding AUROC", 78, [.54, .61, .68, .75, .82]),
        ("eqtl", "B  Causal eQTL AUROC", 517, [.62, .65, .68, .71, .74]),
    ]:
        series = []
        for i, row in enumerate(rows):
            points = [(math.log2(n), rec["auroc"]) for n, rec in sorted(row[task].items())
                      if not rec.get("oom") and rec.get("auroc") is not None]
            series.append(_Series(row["label"], points, PALETTE[i], "" if row["primary"] else "5,3"))
        _plot(doc, _Panel(title, (left, 120, 328, 149), VEP_TICKS, ticks, "Context length (bp)"), series)
    _legend(doc, series, 344)
    primary = next((row for row in rows if row["primary"]), None)
    if primary is not None:
        distance = []
        for key, label, color in [
            ("proximal_le_4k", "Proximal (≤4 kb)", "#536472"),
            ("medium_4k_to_16k", "Medium (4–16 kb)", ACCENT),
            ("distal_gt_16k", "Distal (>16 kb)", "#807249"),
        ]:
            points = [(math.log2(n), value) for n, rec in sorted(primary["eqtl"].items())
                      if (value := rec.get("tss_bin_summary", {}).get(key, {}).get("auroc_mean")) is not None]
            distance.append(_Series(label, points, color))
        _plot(doc, _Panel("C  Chromis-60M-ext eQTL AUROC by distance to TSS",
                          (78, 430, 753, 130), VEP_TICKS, [.46, .54, .62, .70, .78],
                          "Context length (bp)"), distance)
        _legend(doc, [row for row in distance if row.points], 628)
    return [doc.save(out_path)]


def _write_html_table(
    path: Path, title: str, columns: list[str], rows: list[tuple[list[Any], bool]], note: str
) -> Path:
    headers = "".join(f'<th scope="col">{_esc(column)}</th>' for column in columns)
    body = []
    for (first, *values), highlight in rows:
        name, detail = first if isinstance(first, tuple) else (first, "")
        subtitle = f"<small>{_esc(detail)}</small>" if detail else ""
        cells = "".join(f"<td>{_esc(value)}</td>" for value in values)
        row_class = ' class="highlight"' if highlight else ""
        body.append(f'<tr{row_class}><th scope="row">{_esc(name)}{subtitle}</th>{cells}</tr>')
    markup = (
        f"<header><h1>{_esc(title)}</h1></header>"
        f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(body)}</tbody></table>"
        f'<p class="table-note">{_esc(note)}</p>'
    )
    return _write_figure(path, title, (1040, 540), markup, prose=True)


def _benchmark_table(logs_dir: Path, figures_dir: Path) -> Path:
    model_specs = [
        ("NTv2-50M", "Multi-sp. · 300B tok", "eval_sota_ntv2_50m_nt18.json", None, "eval_sota_ntv2_50m_vep.json", "eval_sota_ntv2_50m_vep_probe.json", False, False),
        ("DNABERT-2-117M", "Multi-sp. · 32.5B tok", "eval_sota_dnabert2_117m_nt18.json", None, "eval_sota_dnabert2_117m_vep.json", "eval_sota_dnabert2_117m_vep_probe.json", False, False),
        ("HyenaDNA-32k", "Human · 1-bp conv", "eval_sota_hyenadna_32k_nt18.json", None, "eval_sota_hyenadna_32k_vep.json", "eval_sota_hyenadna_32k_vep_probe.json", False, False),
        ("Caduceus-PS-131k", "Human · 35B · Bi-Mamba", "eval_sota_caduceus_ps_131k_nt18.json", None, "eval_sota_caduceus_ps_131k_vep.json", "eval_sota_caduceus_ps_131k_vep_probe.json", False, False),
        ("Chromis-60M (1.13B)", "GRCh38 · 3:1+PLE", "eval_60m_nt18_lp.json", "eval_60m_gb8_lp.json", "eval_60m_vep.json", "eval_60m_vep_probe.json", True, False),
        ("Chromis-60M-ext (2.70B)", "GRCh38 · 2.70B processed bp", "eval_60m_ext_nt18_lp.json", "eval_60m_ext_gb8_lp.json", None, "eval_60m_ext_vep_probe.json", True, True),
    ]

    table = []
    for name, sub, nt_fn, gb_fn, vep_fn, pr_fn, is_hero, _ in model_specs:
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
        table.append((vals, is_hero))
    return _write_html_table(
        figures_dir / "table_overview.html", "Downstream benchmark overview",
        ["Model", "NT-18 MCC", "NT RC flips", "GB-8 acc.", "VEP 32k", "|ΔLLR|",
         "eQTL 1k / 32k", "ClinVar 1k / 32k", "Probe RC flips"],
        table,
        "VEP and probe columns report AUROC. †DNABERT-2 ran out of GPU memory on the 32k eQTL task.",
    )


def _ablation_table(logs_dir: Path, figures_dir: Path) -> Path:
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

    table = []
    for rid, rname, var, tfn, cfn, nfn, ckey in abl_rows:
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
        table.append(([(vals2[1], vals2[0]), *vals2[2:]], is_hero))
    return _write_html_table(
        figures_dir / "table_ablation.html", "Matched architecture ablation",
        ["Architecture", "Active / PLE", "Val PPL", "chr22 PPL", "chr22 acc.",
         "NT-18 MCC", "4k kbp/s", "131k kbp/s / GB"],
        table,
        "The six variants share the 262.14M-base training budget and locked chr22 evaluation batches.",
    )


def make_html_tables(logs_dir: Path, figures_dir: Path) -> list[Path]:
    return [_benchmark_table(logs_dir, figures_dir), _ablation_table(logs_dir, figures_dir)]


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
# Self-Contained Chromis Editorial HTML Showcase (paper/preview.html)
# =============================================================================


def generate_html_preview(figures_dir: Path, out_path: Path) -> Path:
    """Build the gallery with links to the live HTML figures and print exports."""
    items = []
    for source in sorted(figures_dir.glob("*.html")):
        relative = Path(os.path.relpath(source, out_path.parent))
        label = source.stem.replace("_", " ").title()
        items.append(
            f'<article><h2>{_esc(label)}</h2>'
            f'<a class="figure" href="{_esc(relative.as_posix())}">'
            f'<img src="{_esc(relative.with_suffix(".png").as_posix())}" '
            f'alt="{_esc(label)}" loading="lazy"></a>'
            f'<div class="links"><a href="{_esc(relative.as_posix())}">HTML figure</a>'
            f'<a href="{_esc(relative.with_suffix(".pdf").as_posix())}">PDF</a></div></article>'
        )
    body = "\n".join(items)
    theme = _esc(Path(os.path.relpath(RESEARCH_STYLE, out_path.parent)).as_posix())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chromis | Figures and poster</title>
<link rel="stylesheet" href="{theme}">
<style>
body {{ margin: 0; background: var(--wash); }}
main {{ max-width: 1100px; margin: auto; padding: 36px 22px; }}
header {{ border-bottom: 1px solid var(--rule); padding-bottom: 22px; margin-bottom: 22px; }}
h1 {{ margin: 0 0 14px; letter-spacing: -.04em; font-size: clamp(2rem, 6vw, 3.4rem); }}
h2 {{ font-size: 17px; margin: 0; padding: 14px 16px 0; }}
article {{ margin-bottom: 20px; background: var(--paper); border-top: 1px solid var(--rule); }}
.figure {{ display: block; padding: 10px; }}
img {{ width: 100%; height: auto; display: block; }}
.links, nav {{ display: flex; flex-wrap: wrap; gap: 18px; }}
article .links {{ padding: 0 16px 14px; }}
</style>
</head>
<body><main><header>
<h1>Chromis figures</h1>
<nav><a href="Chromis-paper.pdf">Manuscript PDF</a> <a href="poster.html">HTML poster</a>
<a href="poster.pdf">Poster PDF</a></nav>
</header>{body}</main></body></html>
""",
        encoding="utf-8",
    )
    return out_path


def _render_page(browser: Any, source: Path, formats: list[str]) -> list[Path]:
    """Render an HTML surface and check that its labels fit the print area."""
    page = browser.new_page(viewport={"width": 1200, "height": 1400}, device_scale_factor=2)
    try:
        page.goto(source.resolve().as_uri(), wait_until="load")
        page.evaluate("document.fonts.ready")
        surface = page.locator("main.surface")
        size = surface.bounding_box()
        if size is None:
            raise ValueError(f"No visible figure surface in {source}")
        page.set_viewport_size({"width": math.ceil(size["width"]), "height": math.ceil(size["height"])})
        clipped_labels = surface.evaluate(
            """element => {
                const bounds = element.getBoundingClientRect();
                return [...element.querySelectorAll('.chart-label, h1, h2, p, td, th')]
                    .filter(label => {
                        const rect = label.getBoundingClientRect();
                        return rect.right > bounds.right + 1 || rect.bottom > bounds.bottom + 1
                            || rect.left < bounds.left - 1 || rect.top < bounds.top - 1;
                    })
                    .map(label => label.textContent);
            }"""
        )
        if clipped_labels:
            raise ValueError(f"Labels outside {source.name}: {clipped_labels}")
        saved = []
        for fmt in formats:
            output = source.with_suffix(f".{fmt}")
            if fmt == "png":
                surface.screenshot(path=output)
            else:
                page.pdf(path=output, print_background=True, prefer_css_page_size=True)
            saved.append(output)
        return saved
    finally:
        page.close()


def _export_figures(paths: list[Path], formats: list[str]) -> list[Path]:
    """Render each HTML source to 2× PNG or print PDF using Chromium."""
    if not paths or not formats:
        return []
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as error:
        raise SystemExit("Install Playwright for PDF/PNG export, or use --html-only.") from error
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    exports = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome)
        try:
            for source in paths:
                exports.extend(_render_page(browser, source, formats))
        finally:
            browser.close()
    return exports


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Chromis HTML figures and PDF/PNG exports.")
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--tables-out", type=Path, default=DEFAULT_TABLES_OUT)
    parser.add_argument("--html-out", type=Path, default=DEFAULT_HTML_OUT)
    parser.add_argument("--formats", nargs="+", choices=["pdf", "png"], default=["pdf", "png"])
    parser.add_argument("--html-only", action="store_true", help="Skip Chromium PDF and PNG exports")
    parser.add_argument("--html", action="store_true", help="Generate the HTML gallery")
    parser.add_argument("--tables", action="store_true", help="Generate LaTeX table macros")
    plots = {
        "fig2": (_generate_fig2_html, "fig2_pretraining_curves"),
        "fig3": (_generate_fig3_html, "fig3_efficiency_scaling"),
        "fig4": (_generate_fig4_html, "fig4_downstream_benchmarks"),
        "fig5": (_generate_fig5_html, "fig5_rc_ple_motifs"),
        "fig6": (_generate_fig6_html, "fig6_vep_probe"),
    }
    all_targets = ["fig1", *plots, "summary_tables", "poster", "html", "tables"]
    parser.add_argument("--only", nargs="+", choices=all_targets)
    args = parser.parse_args()
    targets = set(args.only or all_targets)
    if args.tables:
        targets = {"tables"}
    elif args.html:
        targets = {"html"}

    figures = []
    if "fig1" in targets:
        figures.append(_generate_fig1_html(args.figures_dir / "fig1_architecture.html"))
    for name, (generate, filename) in plots.items():
        if name in targets:
            figures.extend(generate(args.logs_dir, args.figures_dir / f"{filename}.html"))
    if "summary_tables" in targets:
        figures.extend(make_html_tables(args.logs_dir, args.figures_dir))

    poster = REPO_ROOT / "paper" / "poster.html"
    renderables = figures + ([poster] if "poster" in targets else [])
    generated = figures + _export_figures(renderables, [] if args.html_only else args.formats)
    if "html" in targets:
        generated.append(generate_html_preview(args.figures_dir, args.html_out))
    if "tables" in targets:
        generated.append(generate_latex_tables(args.logs_dir, args.tables_out))
    for path in generated:
        print(f"[make_figures] Wrote {path}")


if __name__ == "__main__":
    main()
