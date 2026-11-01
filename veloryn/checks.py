"""The check library.

Each check is a pure function of (baseline_profile, current_profile, thresholds) -> list of
Findings. Keeping them pure makes them trivially unit-testable and their results
explainable in a CI report.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

from .profiler import TableProfile


class Severity(str, Enum):
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class Finding:
    check: str
    severity: Severity
    column: Optional[str]
    message: str

    def __str__(self) -> str:
        where = f" [{self.column}]" if self.column else ""
        return f"[{self.severity.value}] {self.check}{where}: {self.message}"


def check_row_count_drop(base: TableProfile, cur: TableProfile, max_drop: float = 0.20) -> List[Finding]:
    """Fail if row count falls by more than max_drop vs. baseline."""
    if base.row_count == 0:
        return []
    drop = (base.row_count - cur.row_count) / base.row_count
    if drop > max_drop:
        return [Finding(
            "row_count_drop", Severity.FAIL, None,
            f"row count fell {drop:.0%} ({base.row_count} -> {cur.row_count}), limit {max_drop:.0%}",
        )]
    return []


def check_null_spike(base: TableProfile, cur: TableProfile, max_increase: float = 0.10) -> List[Finding]:
    """Fail if any column's null fraction rose by more than max_increase (absolute)."""
    findings: List[Finding] = []
    for name, cur_col in cur.columns.items():
        base_col = base.columns.get(name)
        if base_col is None:
            continue
        delta = cur_col.null_fraction - base_col.null_fraction
        if delta > max_increase:
            findings.append(Finding(
                "null_spike", Severity.FAIL, name,
                f"null rate rose {delta:.0%} ({base_col.null_fraction:.0%} -> {cur_col.null_fraction:.0%})",
            ))
    return findings


def check_schema_drift(base: TableProfile, cur: TableProfile) -> List[Finding]:
    """Fail on removed columns or incompatible type changes; warn on new columns."""
    findings: List[Finding] = []
    for name, base_col in base.columns.items():
        cur_col = cur.columns.get(name)
        if cur_col is None:
            findings.append(Finding("schema_drift", Severity.FAIL, name, "column removed"))
        elif cur_col.type != base_col.type:
            findings.append(Finding(
                "schema_drift", Severity.FAIL, name,
                f"type changed {base_col.type} -> {cur_col.type}",
            ))
    for name in cur.columns:
        if name not in base.columns:
            findings.append(Finding("schema_drift", Severity.WARN, name, "new column added"))
    return findings


def check_uniqueness(cur: TableProfile, key: str) -> List[Finding]:
    """Fail if a column expected to be unique has distinct_fraction < 1.0."""
    col = cur.columns.get(key)
    if col is None:
        return [Finding("uniqueness", Severity.FAIL, key, "key column not found")]
    if col.distinct_fraction < 0.999:
        return [Finding(
            "uniqueness", Severity.FAIL, key,
            f"not unique: distinct fraction {col.distinct_fraction:.3f}",
        )]
    return []


def check_freshness(cur: TableProfile, max_age_minutes: int, now: Optional[datetime] = None) -> List[Finding]:
    """Fail if the newest row is older than max_age_minutes."""
    if cur.max_timestamp is None:
        return []
    now = now or datetime.now(timezone.utc)
    try:
        latest = datetime.fromisoformat(cur.max_timestamp.replace("Z", "+00:00"))
        if latest.tzinfo is None:
            latest = latest.replace(tzinfo=timezone.utc)
    except ValueError:
        return [Finding("freshness", Severity.WARN, None, f"unparseable timestamp {cur.max_timestamp!r}")]
    age_min = (now - latest).total_seconds() / 60
    if age_min > max_age_minutes:
        return [Finding(
            "freshness", Severity.FAIL, None,
            f"data is {age_min:.0f} min old, SLA is {max_age_minutes} min",
        )]
    return []
