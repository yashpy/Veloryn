"""Veloryn CLI: profile / baseline / check."""

from __future__ import annotations

import argparse
import sys

import duckdb

from .baseline import load_baseline, save_baseline
from .engine import CheckConfig, run_checks
from .profiler import profile_table


def _connect(db: str):
    return duckdb.connect(db)


def _cmd_profile(args) -> int:
    con = _connect(args.db)
    prof = profile_table(con, args.table, args.timestamp_col)
    import json

    print(json.dumps(prof.to_dict(), indent=2))
    return 0


def _cmd_baseline(args) -> int:
    con = _connect(args.db)
    prof = profile_table(con, args.table, args.timestamp_col)
    save_baseline(prof, args.out)
    print(f"Veloryn: baseline for '{args.table}' ({prof.row_count} rows) -> {args.out}")
    return 0


def _cmd_check(args) -> int:
    con = _connect(args.db)
    current = profile_table(con, args.table, args.timestamp_col)
    baseline = load_baseline(args.baseline)
    cfg = CheckConfig(
        max_row_drop=args.max_row_drop,
        max_null_increase=args.max_null_increase,
        unique_key=args.unique_key,
        freshness_minutes=args.freshness_minutes,
    )
    report = run_checks(baseline, current, cfg)
    print(report.render())
    return 1 if report.failed else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="veloryn", description="Data-reliability checks for CI.")
    p.add_argument("--timestamp-col", default=None, help="column used for freshness checks")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("profile", help="print a table profile")
    pr.add_argument("--db", required=True)
    pr.add_argument("--table", required=True)
    pr.set_defaults(func=_cmd_profile)

    b = sub.add_parser("baseline", help="save a known-good baseline")
    b.add_argument("--db", required=True)
    b.add_argument("--table", required=True)
    b.add_argument("--out", required=True)
    b.set_defaults(func=_cmd_baseline)

    c = sub.add_parser("check", help="check a table against a baseline (CI gate)")
    c.add_argument("--db", required=True)
    c.add_argument("--table", required=True)
    c.add_argument("--baseline", required=True)
    c.add_argument("--max-row-drop", type=float, default=0.20)
    c.add_argument("--max-null-increase", type=float, default=0.10)
    c.add_argument("--unique-key", default=None)
    c.add_argument("--freshness-minutes", type=int, default=None)
    c.set_defaults(func=_cmd_check)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
