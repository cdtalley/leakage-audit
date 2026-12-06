"""Command line interface.

leakage-audit scan data.csv --target churned --cutoff-col snapshot_date
leakage-audit demo --out docs
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from leakage_audit.audit import AuditConfig, Severity, audit


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="leakage-audit", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    scan = sub.add_parser("scan", help="audit a CSV or Parquet file")
    scan.add_argument("path", type=Path)
    scan.add_argument("--target", required=True)
    g = scan.add_mutually_exclusive_group()
    g.add_argument("--cutoff-col", help="per-row prediction timestamp column")
    g.add_argument("--cutoff", help="single global prediction time, e.g. 2025-06-30")
    scan.add_argument("--exclude", nargs="*", default=[], help="columns to skip")
    scan.add_argument("--json", type=Path, help="also write findings as JSON")
    scan.add_argument(
        "--fail-on",
        choices=[s.name.lower() for s in Severity],
        help="exit 1 if any finding is at or above this severity (CI gate)",
    )

    demo = sub.add_parser("demo", help="run the synthetic churn demo")
    demo.add_argument("--out", type=Path, default=Path("docs"))
    demo.add_argument("--n", type=int, default=6000)
    demo.add_argument("--seed", type=int, default=42)
    return p


def _load(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.cmd == "demo":
        from leakage_audit.demo import run_demo

        summary = run_demo(args.out, n=args.n, seed=args.seed)
        print(json.dumps(summary, indent=2))
        print(f"\nArtifacts written to {args.out}/")
        return 0

    df = _load(args.path)
    cfg = AuditConfig(
        target=args.target, cutoff_col=args.cutoff_col, cutoff=args.cutoff, exclude=args.exclude
    )
    report = audit(df, cfg)
    print(report.to_markdown())
    if args.json:
        args.json.write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    if args.fail_on:
        threshold = Severity[args.fail_on.upper()]
        worst = report.worst()
        if worst is not None and worst >= threshold:
            print(f"FAIL: findings at or above '{args.fail_on}'", file=sys.stderr)
            return 1
    return 0
