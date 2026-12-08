#!/usr/bin/env python3
"""Colab Compute Unit Budget Ledger & Audit Tool (Hard Cap: 2,500 units)."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

TOTAL_CAP = 2500.0
PHASE_CAPS = {
    "phase0": 30.0,
    "phase1": 150.0,
    "phase2": 750.0,
    "phase3": 800.0,
    "phase4": 450.0,
    "reserve": 320.0,
}
DEFAULT_RATES = {
    "CPU": 0.1,
    "T4": 2.0,
    "L4": 5.0,
    "A100": 13.0,
    "H100": 25.0,
}

REPO_ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = REPO_ROOT / "experiments" / "BUDGET_LEDGER.csv"


def load_rows() -> list[dict[str, str]]:
    if not LEDGER_PATH.exists():
        return []
    with LEDGER_PATH.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_summary(_args: argparse.Namespace) -> None:
    rows = load_rows()
    by_phase: dict[str, float] = defaultdict(float)
    total = 0.0
    for row in rows:
        units = float(row["estimated_units"])
        by_phase[row["phase"]] += units
        total += units

    print("=== DeltaKmer Colab Compute Budget Summary ===")
    print(f"Total Spent:     {total:7.2f} / {TOTAL_CAP:.2f} units ({100.0 * total / TOTAL_CAP:.1f}%)")
    print(f"Total Remaining: {TOTAL_CAP - total:7.2f} units")
    print()
    print(f"{'Phase':<10} {'Spent':>9} {'Cap':>9} {'Remaining':>10} {'Status':>10}")
    print("-" * 52)
    for phase, cap in PHASE_CAPS.items():
        spent = by_phase.get(phase, 0.0)
        rem = cap - spent
        status = "OK" if rem >= 0 else "OVER CAP!"
        print(f"{phase:<10} {spent:9.2f} {cap:9.2f} {rem:10.2f} {status:>10}")


def cmd_log(args: argparse.Namespace) -> None:
    gpu = args.gpu.upper()
    rate = args.rate if args.rate is not None else DEFAULT_RATES.get(gpu, 13.0)
    units = round((args.minutes / 60.0) * rate, 2)
    phase = args.phase.lower()
    if phase not in PHASE_CAPS:
        raise SystemExit(f"Unknown phase '{phase}'. Choose from: {', '.join(PHASE_CAPS)}")

    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not LEDGER_PATH.exists() or LEDGER_PATH.stat().st_size == 0
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with LEDGER_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "timestamp_utc", "phase", "run_id", "gpu", "minutes",
                "rate_units_per_hr", "estimated_units", "status", "notes"
            ])
        writer.writerow([
            ts, phase, args.run_id, gpu, f"{args.minutes:.1f}",
            f"{rate:.2f}", f"{units:.2f}", args.status, args.notes
        ])

    print(f"[budget] Logged {units:.2f} units ({gpu}, {args.minutes:.1f} min) under {phase} [{args.run_id}].")
    cmd_summary(args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track Colab compute unit budget.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sum = sub.add_parser("summary", help="Show current budget summary")
    p_sum.set_defaults(func=cmd_summary)

    p_log = sub.add_parser("log", help="Log a completed Colab GPU session")
    p_log.add_argument("--phase", required=True, help="phase0..phase4 or reserve")
    p_log.add_argument("--gpu", required=True, help="CPU | T4 | L4 | A100 | H100")
    p_log.add_argument("--minutes", type=float, required=True, help="Wall-clock minutes used")
    p_log.add_argument("--run-id", required=True, help="Unique run identifier")
    p_log.add_argument("--status", default="completed", help="completed | failed | stopped")
    p_log.add_argument("--rate", type=float, default=None, help="Override units/hr burn rate")
    p_log.add_argument("--notes", default="", help="Brief description of what ran")
    p_log.set_defaults(func=cmd_log)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
