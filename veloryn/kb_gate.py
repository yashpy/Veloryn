"""Run the Veloryn data checks on a chatbot knowledge base (JSONL)."""

from __future__ import annotations

import duckdb

from .engine import CheckConfig, Report, run_checks
from .profiler import TableProfile, profile_table


def profile_kb(path: str) -> TableProfile:
    con = duckdb.connect(":memory:")
    try:
        con.read_json(path, format="newline_delimited").create("kb")
        return profile_table(con, "kb")
    finally:
        con.close()


def check_kb(baseline: TableProfile, path: str, max_row_drop: float = 0.20) -> Report:
    """Every doc needs a unique doc_id, and no field may gain nulls."""
    cfg = CheckConfig(max_row_drop=max_row_drop, max_null_increase=0.0, unique_key="doc_id")
    return run_checks(baseline, profile_kb(path), cfg)
