"""Veloryn CLI: gates for data (profile / baseline / check) and AI (kb-* / eval / ask)."""

from __future__ import annotations

import argparse
import sys

import duckdb

from velorynai.chatbot import Chatbot
from velorynai.evaluation import evaluate
from velorynai.retriever import Retriever

from .baseline import load_baseline, save_baseline
from .engine import CheckConfig, run_checks
from .eval_gate import check_eval, load_eval_baseline, save_eval_baseline
from .kb_gate import check_kb, profile_kb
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


def _cmd_kb_baseline(args) -> int:
    prof = profile_kb(args.kb)
    save_baseline(prof, args.out)
    print(f"Veloryn: knowledge-base baseline ({prof.row_count} docs) -> {args.out}")
    return 0


def _kb_ok(args, out) -> bool:
    try:
        report = check_kb(load_baseline(args.baseline), args.kb, args.max_row_drop)
    except duckdb.Error as exc:
        print(f"[FAIL] kb_unreadable: {exc}\n\nVeloryn: FAILED.", file=out)
        return False
    print(report.render(), file=out)
    return not report.failed


def _cmd_kb_check(args) -> int:
    return 0 if _kb_ok(args, sys.stdout) else 1


def _cmd_eval(args) -> int:
    result = evaluate(args.kb, args.eval, args.k)
    print(result.render())
    if args.save_baseline:
        save_eval_baseline(result, args.save_baseline)
        print(f"Veloryn: eval baseline -> {args.save_baseline}")
    if not args.baseline:
        return 0
    report = check_eval(load_eval_baseline(args.baseline), result, args.max_drop)
    print(report.render())
    return 1 if report.failed else 0


def _cmd_ask(args) -> int:
    if args.baseline and not _kb_ok(args, sys.stderr):
        print("Veloryn: knowledge base failed its checks, not answering.", file=sys.stderr)
        return 1
    ans = Chatbot(Retriever.from_jsonl(args.kb), k=args.k).ask(args.question)
    print(ans.text)
    print(f"citations: {', '.join(ans.citations) or '(none)'}")
    print(f"confidence: {ans.confidence:.3f}  escalate={ans.escalate}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="veloryn", description="Reliability gates for data and AI.")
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

    kb = sub.add_parser("kb-baseline", help="save a known-good knowledge-base baseline")
    kb.add_argument("--kb", required=True)
    kb.add_argument("--out", required=True)
    kb.set_defaults(func=_cmd_kb_baseline)

    kc = sub.add_parser("kb-check", help="check a knowledge base against a baseline (CI gate)")
    kc.add_argument("--kb", required=True)
    kc.add_argument("--baseline", required=True)
    kc.add_argument("--max-row-drop", type=float, default=0.20)
    kc.set_defaults(func=_cmd_kb_check)

    e = sub.add_parser("eval", help="score the chatbot; with --baseline, fail on a regression")
    e.add_argument("--kb", required=True)
    e.add_argument("--eval", required=True)
    e.add_argument("--k", type=int, default=3)
    e.add_argument("--baseline", default=None)
    e.add_argument("--save-baseline", default=None)
    e.add_argument("--max-drop", type=float, default=0.05)
    e.set_defaults(func=_cmd_eval)

    a = sub.add_parser("ask", help="ask the chatbot; with --baseline, only if the KB is healthy")
    a.add_argument("question")
    a.add_argument("--kb", required=True)
    a.add_argument("--k", type=int, default=3)
    a.add_argument("--baseline", default=None, help="knowledge-base baseline to check first")
    a.add_argument("--max-row-drop", type=float, default=0.20)
    a.set_defaults(func=_cmd_ask)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
